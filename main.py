"""사고 영상 한 건을 분석하고 과실비율 RAG 결과를 함께 반환한다."""
import argparse
import ast
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import re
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
    """평가 셀까지 실행되는 스크립트에서 한 건의 VLM 검색에 쓰는 정의만 로드한다."""
    from dotenv import load_dotenv
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_core.documents import Document
    from langchain_openai import ChatOpenAI
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    load_dotenv(RAG_DIR / ".env")
    path = RAG_DIR / "embedding_retrieval.py"
    functions = {"load_txt_pages", "create_llm_analysis_json", "format_rag_prompt"}
    settings = {"doc_vlm", "text_spliter", "split_vlm", "embeddings", "TOP_K", "RAG_PROMPT"}
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    tree.body = [
        node for node in tree.body
        if (isinstance(node, ast.FunctionDef) and node.name in functions)
        or (isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in settings)
    ]
    scope = {
        "rag_dir": RAG_DIR, "json": json, "re": re, "Document": Document,
        "HuggingFaceEmbeddings": HuggingFaceEmbeddings,
        "RecursiveCharacterTextSplitter": RecursiveCharacterTextSplitter,
        "llm": ChatOpenAI(model="gpt-4o", temperature=0).bind(response_format={"type": "json_object"}),
    }
    exec(compile(tree, str(path), "exec"), scope)
    embedding_config = next(ast.dump(node.value) for node in tree.body
                            if isinstance(node, ast.Assign) and node.targets[0].id == "embeddings")
    store = _persistent_index(scope["split_vlm"], scope["embeddings"], embedding_config,
                              RAG_DIR / ".cache" / "vlm")
    return store.as_retriever(search_kwargs={"k": scope["TOP_K"]}), scope["format_rag_prompt"], scope["llm"]


def run(video_path, accident_time_s=None):
    """FullPipeline.run의 전체 결과와 RAG 판단을 JSON 직렬화 가능한 dict로 반환한다."""
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없습니다: {video}")

    # situation 내부의 common, infer 등은 스크립트 디렉터리 기준으로 import된다.
    situation_dir = str(ROOT / "situation")
    if situation_dir not in sys.path:
        sys.path.insert(0, situation_dir)
    from situation.full_pipeline import FullPipeline

    analysis = FullPipeline().run(str(video), accident_time_s=accident_time_s)
    case = {key: analysis[key] for key in ("video_name", "my_side", "my_side_prob", "collision_time_s")}
    case["viewpoint"] = analysis["situation"]["viewpoint"]
    case["situation"] = analysis["situation_text"]

    retriever, format_rag_prompt, llm = _load_rag()
    query = "\n".join(obs.get("text") or f"{obs['attr']} {obs['value']}" for obs in case["situation"])
    docs = retriever.invoke(query) if query else []
    prompt = format_rag_prompt(case, docs, extraction_method="vlm")
    answer = json.loads(llm.invoke(prompt).content)
    if not isinstance(answer, dict):
        raise ValueError("RAG 응답은 JSON 객체여야 합니다.")
    return {
        "analysis": analysis,
        "rag": answer,
        "retrieved_pages": [doc.metadata["page"] for doc in docs],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="영상 한 건의 M2·M3 분석과 과실비율 RAG 실행")
    parser.add_argument("--video", required=True, type=Path, help="사고 영상 파일 경로")
    parser.add_argument("--accident-time", type=float, help="원본 영상에서 사고가 발생한 시점(초)")
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        output = run(args.video, args.accident_time)
    print(json.dumps(output, ensure_ascii=False, indent=2))
