# %%
import re
import time
from pathlib import Path
import os
import time
import pickle
from typing import Optional, List

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter # 문서 청크 분할기
from langchain_community.vectorstores import FAISS #벡터 저장소
from langchain_community.embeddings import HuggingFaceEmbeddings #임베딩 모델
from langchain_openai import ChatOpenAI


from dotenv import load_dotenv

load_dotenv()

pdf_path = os.getenv("PDF_PATH")

# %% 저장한 추출 텍스트를 페이지 순서대로 읽기
rag_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
if (rag_dir / "RAG").is_dir():
    rag_dir = rag_dir / "RAG"


def load_txt_pages(path, page_header, first_page):
    text = path.read_text(encoding="utf-8")
    pages = (page for page in re.split(page_header, text) if page)
    return [
        Document(page_content=page, metadata={"page": number})
        for number, page in enumerate(pages, start=first_page)
    ]


# PyMuPDF4LLM 추출본은 표지 다음 페이지부터 반복 머리말이 있다.
docs_4llm = load_txt_pages(
    rag_dir / "docs_4llm.txt", r"(?m)(?=^\*\*자동차사고 과실비율 인정기준 │\*\*)", first_page=0,
)
doc_vlm = load_txt_pages(rag_dir / "docs_vim.txt", r"(?=# PDF \d+쪽)", first_page=1)

# %% 청크 생성
text_spliter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=[" "],
    length_function=len,
)

split_4llm = text_spliter.split_documents(docs_4llm)
split_vlm = text_spliter.split_documents(doc_vlm)

print(f"PyMuPDF4LLMLoader: {len(split_4llm)} chunks created.")
print(f"[VLM] GPT-4o: {len(split_vlm)} chunks created.")


# %% 임베딩 모델 생성
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

TOP_K = 5

# %% 평가 사례 로드. 한 건은 {"input": 영상 분석 JSON, "answer": 채점용 정답}이다.
import json
from importlib import reload

try:
    from RAG import evaluate_rag as rag_eval
except ModuleNotFoundError as exc:
    if exc.name != "RAG":
        raise
    import evaluate_rag as rag_eval

# Interactive 창에서 이 셀을 다시 실행하면 디스크에 저장된 채점 함수를 사용한다.
rag_eval = reload(rag_eval)


def create_llm_analysis_json(case_input: dict) -> dict:
    return {key: value for key, value in case_input.items() if key not in ("top3", "type", "my_fault")}


def load_questions(inputs_path, answers_path):
    inputs = json.loads(inputs_path.read_text(encoding="utf-8"))
    answers = {}
    with answers_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            name = row["video_name"]
            if name in answers:
                raise ValueError(f"중복된 정답 video_name: {name}")
            answers[name] = rag_eval.comparison_answer(row["answer"])
    return [
        {"input": create_llm_analysis_json(item), "answer": answers[item["video_name"]]}
        for item in inputs
    ]


dev_questions = load_questions(
    inputs_path=rag_dir / "rag_cases_dev_inputs.json",
    answers_path=rag_dir / "rag_cases_dev.jsonl",
)
print(f"개발 평가 사례 {len(dev_questions)}건")

# %% llm생성
import json

llm = ChatOpenAI(model="gpt-4o", temperature=0)
RAG_PROMPT = """영상 분석 관찰값과 검색된 과실비율 인정기준 청크를 대조해 사고 상황과 과실비율을 판단하세요.

[영상 분석 입력]
{analysis_json}

[검색된 PDF 청크]
{retrieved_context}

[판단 규칙]
1. situation은 영상 모델의 예측이며 prob는 각 예측의 신뢰도입니다. 도표와 세부 항목을 적용하기 전에 각 필수 조건에 대응하는 situation의 attr, value를 차량별로 확인하고 사용한 값을 json_evidence에 기록하세요. other_direction은 상대 차량이 접근한 방향입니다. 맞은편에서 접근했다는 값만으로 상대 차량의 좌회전을 추정하지 마세요. PDF에만 나오는 조건은 reason에 '미확인'으로 명시하세요. 미확인 조건에 따라 도표의 적용 여부나 기본비율이 달라지면 status는 insufficient_evidence, fault_percent의 A와 B 및 label_rate_A는 null로 두세요. video_name은 사례 식별자입니다.
2. place는 확인한 장소를 "사거리교차로(신호등있음)", "사거리교차로(신호등없음)", "T자형교차로", "회전교차로" 중 하나로 적으세요. 신호 색만으로 교차로 모양을 추정하지 마세요. my_side는 촬영 차량이 데이터셋의 A인지 B인지에 대한 예측입니다. 입력 my_side와 my_side_prob를 참고하고 관찰이나 역할 대응이 모호하면 null로 두세요.
3. 도표 A/B와 데이터셋 A/B의 대응을 확인하고 reason에 적으세요. fault_percent는 선택한 세부 항목의 PDF 기본 과실비율을 데이터셋 A/B 순서로 옮긴 값입니다. 값은 0~100의 숫자로 쓰고 합계는 100이어야 합니다. 대응이나 기본비율이 불확실하면 A, B 모두 null로 두세요.
4. label_rate_A에는 이 영상의 A 과실비율 예측을 적으세요. 조정을 적용하려면 관찰된 사실, 해당 PDF 수정요소와 조정값이 모두 있어야 합니다. 기본비율만 확인되면 label_rate_A는 null입니다. 알고 있는 기본비율과 최종비율이 같은 경우에도 그 판단 근거를 적으세요.
5. chart는 PDF 도표 번호이고 chart_item은 적용한 세부 항목입니다. pdf_quote는 근거 청크에서 그대로 인용하고 pdf_page에는 그 청크 머리말의 PDF 페이지 번호를 적으세요. printed_page는 같은 청크에서 인쇄 쪽수가 확인될 때만 적으세요. json_evidence는 실제로 사용한 입력값을 {{"path": ["situation", 0, "value"], "value": "<실제 값>"}} 형식으로 기록하세요.
6. 기본비율을 확정할 수 없으면 insufficient_evidence, 기본비율만 확인되면 base_only, 영상별 최종비율까지 뒷받침되면 resolved입니다. 검색 결과가 비었거나 여러 도표를 구분할 조건이 부족하면 판단을 보류하고 reason에 필요한 정보를 적으세요.
7. 각 필드를 독립적으로 판단하세요. 비율을 보류해도 situation에 있는 관찰은 accident_situation에 "영상 모델은 …로 예측했다"라고 한국어로 요약하고 해당 입력 경로를 json_evidence에 남기세요. 도표의 적용이 불확실하다는 이유만으로 관찰값을 지우지 마세요.
8. 비율을 보류할 때는 검색 청크 중 관찰과 양립하며 같은 청크에서 번호와 적용 조건을 직접 인용할 수 있는 도표를 찾아 candidate에 적으세요. pdf_quote에는 원문을 그대로 쓰고, missing_conditions에는 아직 확인할 조건을 한국어로 적으세요. 후보가 없으면 candidate는 null입니다. 후보의 비율을 확정 답변에 옮기지 마세요. reason 등 설명은 한국어로 쓰세요.

[출력 형식]
JSON 객체 하나만 출력하세요. place, fault_percent, label_rate_A, my_side는 채점용 예측값입니다. 확인하지 못한 값은 null, 관찰 근거가 없으면 빈 배열을 쓰세요.
{{
  "place": null,
  "fault_percent": {{"A": null, "B": null}},
  "label_rate_A": null,
  "my_side": null,
  "status": "insufficient_evidence",
  "chart": null,
  "chart_item": null,
  "pdf_page": null,
  "printed_page": null,
  "accident_situation": null,
  "pdf_quote": null,
  "json_evidence": [],
  "candidate": null,
  "reason": ""
}}
"""


def format_rag_prompt(case_input: dict, retrieved_docs: list[Document], *, extraction_method="vlm") -> str:
    """retriever가 반환한 청크에 페이지 정보를 붙여 분석 입력과 함께 전달한다."""
    page_offset = {"vlm": 0, "pymupdf4llm": 1}[extraction_method]
    sections = []
    for doc in retrieved_docs:
        page = doc.metadata.get("page")
        page_label = f"{page + page_offset}쪽" if isinstance(page, int) else "확인 불가"
        sections.append(f"[PDF 페이지: {page_label}]\n{doc.page_content}")
    return RAG_PROMPT.format(
        analysis_json=json.dumps(create_llm_analysis_json(case_input), ensure_ascii=False),
        retrieved_context="\n---\n".join(sections) or "(검색된 근거 없음)",
    )



# %% FAISS 기반 RAG 실행 후 평가
def run_rag_on_splits(splits, name: str, num_questions: int = 5, *,
                      questions=None, extraction_method="vlm"):
    if not splits:
        print(f"{name}: splits is empty.")
        return []

    print(f"[{name}] 청크 {len(splits):,}개 임베딩 및 FAISS 인덱스 생성 시작", flush=True)
    index_start = time.perf_counter()
    vs = FAISS.from_documents(splits, embeddings)
    print(f"[{name}] 인덱스 준비 완료 ({time.perf_counter() - index_start:.1f}초)", flush=True)
    retriever = vs.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})
    results = []
    cases = dev_questions if questions is None else questions

    for case in cases[:num_questions]:
        case_input = case["input"]
        query = "\n".join(
            obs.get("text") or f"{obs['attr']} {obs['value']}"
            for obs in case_input.get("situation") or []
        )
        start_time = time.perf_counter()
        docs = retriever.invoke(query) if query else []
        prompt = format_rag_prompt(case_input, docs, extraction_method=extraction_method)
        print(f"[{name}] {case_input['video_name']} · 검색된 청크 {len(docs)}개 · GPT 호출 시작", flush=True)
        response = llm.invoke([HumanMessage(content=prompt)])
        elapsed_sec = time.perf_counter() - start_time

        ans = response.content if hasattr(response, "content") else str(response)
        results.append({
            "response_from_llm": response,
            "llm_answer": ans,
            "input": case_input,
            "expected_answer": case["answer"],
            "retrieval_query": query,
            "retrieved_docs": docs
        })
    return results


# %% PyMuPDF4LLM 추출본으로 RAG 실행 및 결과 출력
res_4LLMpdf = run_rag_on_splits(
    split_4llm, "PyMuPDF4LLM", num_questions=10, questions=dev_questions, extraction_method="pymupdf4llm",
)
for r in res_4LLMpdf:
    print("Q:", json.dumps(r["input"], ensure_ascii=False))
    print("  정답:", json.dumps(r["expected_answer"], ensure_ascii=False))
    print("  검색된 PDF 페이지(순위순):", [d.metadata["page"] + 1 for d in r["retrieved_docs"]])
    print("  LLM 답변:", r["llm_answer"])
    print("  LLM 전체 응답", r["response_from_llm"])
    print()


# %% VLM 추출본으로 RAG 실행 및 결과 출력
res_vlm = run_rag_on_splits(
    split_vlm, "VLM", num_questions=10, questions=dev_questions, extraction_method="vlm",
)
for r in res_vlm:
    print("Q:", json.dumps(r["input"], ensure_ascii=False))
    print("  정답:", json.dumps(r["expected_answer"], ensure_ascii=False))
    print("  검색된 PDF 페이지(순위순):", [d.metadata["page"] + 1 for d in r["retrieved_docs"]])
    print("  LLM 답변:", r["llm_answer"])
    print("  LLM 전체 응답", r["response_from_llm"])
    print()
    # print("Q:", json.dumps(r["input"], ensure_ascii=False))
    # print("  정답:", json.dumps(r["expected_answer"], ensure_ascii=False))
    # print("  검색된 PDF 페이지(순위순):", [d.metadata["page"] for d in r["retrieved_docs"]])
    # print("  LLM 답변:", r["answer"])
    # if r["candidate_pdf_matched"] is not None:
    #     print("  후보 도표·페이지·인용 일치:", r["candidate_pdf_matched"])
    # print(f"  JSON 파싱: {r['valid_json']}, 항목별 일치: {r['field_matches']}")
    # print(f"  판정 상태: {r['status']}, 전체 일치: {r['exact_match']}, 근거성: {r['grounded']}, 속도: {r['elapsed']:.2f}s")
    # if r["grounded"]:
    #     pdf = r["grounded_evidence"]["pdf"]
    #     print(f"  근거: [{pdf['chart']}] {pdf['quote']}")
    # print()
