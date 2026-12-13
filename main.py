"""사고 영상 한 건을 분석하고 과실비율 RAG 결과를 함께 반환한다."""
import argparse
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent
RAG_DIR = ROOT / "RAG"


def _persistent_index(chunks, embeddings, embedding_config, cache_dir):
    """같은 청크·모델 설정으로 만든 FAISS 인덱스를 다음 프로세스에서도 사용한다."""
    import faiss
    from filelock import FileLock
    from langchain_community.docstore.in_memory import InMemoryDocstore
    from langchain_community.vectorstores import FAISS

    if not chunks:
        raise ValueError("과실비율 기준서에서 검색할 청크를 찾지 못했습니다.")
    digest = hashlib.sha256(embedding_config.encode())
    for doc in chunks:
        record = json.dumps([doc.metadata, doc.page_content], ensure_ascii=False, sort_keys=True)
        digest.update(record.encode() + b"\n")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{digest.hexdigest()}.faiss"
    ids = [str(i) for i in range(len(chunks))]
    with FileLock(str(path) + ".lock"):
        if path.exists():
            index = faiss.read_index(str(path))
            if index.ntotal != len(chunks):
                raise ValueError(f"저장된 인덱스의 청크 수가 맞지 않습니다: {path}")
            print(f"[VLM] 저장한 인덱스 사용: {path}", file=sys.stderr)
            return FAISS(embeddings, index, InMemoryDocstore(dict(zip(ids, chunks))), dict(enumerate(ids)))

        print(f"[VLM] 기준서 청크 {len(chunks)}개 임베딩 시작", file=sys.stderr)
        store = FAISS.from_documents(chunks, embeddings, ids=ids)
        with NamedTemporaryFile(dir=cache_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            faiss.write_index(store.index, str(tmp_path))
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)
        print(f"[VLM] 인덱스 저장: {path}", file=sys.stderr)
        return store


def _load_rag():
    """웹과 CLI에서 공유하는 검색기와 JSON 응답 모델을 준비한다."""
    from dotenv import load_dotenv
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_openai import ChatOpenAI

    from RAG.embedding_retrieval import EMBEDDING_CONFIG, TOP_K, load_chunks

    load_dotenv(RAG_DIR / ".env")
    llm = ChatOpenAI(model="gpt-4o", temperature=0).bind(response_format={"type": "json_object"})
    embeddings = HuggingFaceEmbeddings(**EMBEDDING_CONFIG)
    config = json.dumps(EMBEDDING_CONFIG, sort_keys=True)
    store = _persistent_index(load_chunks(), embeddings, config, RAG_DIR / ".cache" / "vlm")
    return store.as_retriever(search_kwargs={"k": TOP_K}), llm


def run_rag(case, rag):
    """같은 상황 단서로 기준서를 검색하고 분리된 메시지로 근거 판단을 요청한다."""
    from RAG.embedding_retrieval import build_query, format_rag_prompt

    retriever, llm = rag
    query = build_query(case)
    docs = retriever.invoke(query) if query else []
    answer = json.loads(llm.invoke(format_rag_prompt(case, docs)).content)
    if not isinstance(answer, dict):
        raise ValueError("RAG 응답은 JSON 객체여야 합니다.")
    return answer, docs


def run(video_path, accident_time_s=None, *, user_answers=None):
    """FullPipeline.run의 전체 결과와 RAG 판단을 JSON 직렬화 가능한 dict로 반환한다."""
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video}")

    # situation 내부의 common, infer 등은 스크립트 디렉터리 기준으로 import된다.
    situation_dir = str(ROOT / "situation")
    if situation_dir not in sys.path:
        sys.path.insert(0, situation_dir)
    from situation.full_pipeline import TYPE_DESC, FullPipeline

    analysis = FullPipeline().run(str(video), accident_time_s=accident_time_s, user_answers=user_answers)
    case = {
        **analysis,
        "viewpoint": analysis["situation"]["viewpoint"],
        "situation": analysis["situation_text"],
    }
    if analysis.get("top3"):   # 영상 모델 1안 유형 (demo/api_server.py와 같은 입력)
        t = analysis["top3"][0]
        case["predicted_type"] = {"type": int(t["type"]), "desc": TYPE_DESC.get(int(t["type"]))}
    answer, docs = run_rag(case, _load_rag())
    return {
        "analysis": analysis,
        "rag": answer,
        "retrieved_pages": [doc.metadata["page"] for doc in docs],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="영상 한 건의 M2·M3 분석과 과실비율 RAG 실행")
    parser.add_argument("--video", required=True, type=Path, help="사고 영상 파일 경로")
    parser.add_argument("--accident-time", type=float, help="원본 영상에서 사고가 발생한 시점(초)")
    parser.add_argument("--answers", nargs="*", default=[], metavar="KEY=VALUE",
                        help="사용자 답 (예: my_progress=left other_direction=opposite)")
    args = parser.parse_args()
    try:
        user_answers = dict(item.split("=", 1) for item in args.answers)
    except ValueError:
        parser.error("--answers는 KEY=VALUE 형식이어야 합니다.")
    with redirect_stdout(sys.stderr):
        output = run(args.video, args.accident_time, user_answers=user_answers)
    print(json.dumps(output, ensure_ascii=False, indent=2))
