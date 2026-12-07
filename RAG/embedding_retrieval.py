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


test_questions = json.loads((rag_dir / "test_questions.json").read_text(encoding="utf-8"))
print(f"테스트 사례 {len(test_questions)}건")

# %% llm생성
llm = ChatOpenAI(model="gpt-4o", temperature=0)
RAG_PROMPT = """영상 분석 관찰값과 검색된 과실비율 인정기준 청크를 대조해 사고 상황과 과실비율을 판단하세요.

[영상 분석 입력]
{analysis_json}

[검색된 PDF 청크]
{retrieved_context}

[먼저 사고 장면을 재구성하세요]
PDF를 읽기 전에 situation 배열에서 다음 네 질문에 각각 답하세요. attr와 value를 기준으로 읽고 text는 보조 설명으로 사용하세요.
- 촬영차는 어떻게 움직였나? my_progress는 실제 진행 동작의 예측입니다. my_signal은 촬영차 신호이므로 green_left만으로 좌회전 동작을 채우지 마세요.
- 상대차는 어디에서 접근했나? other_direction의 left/right/opposite는 촬영차 기준 접근 방향입니다. 상대차의 회전 동작이나 신호는 별도의 관찰이 필요합니다.
- 누가 먼저 진입했나? my_entry의 first는 촬영차 선진입, later는 상대차 선진입, simultaneous는 거의 동시 진입입니다.
- 촬영차 신호는 무엇인가? my_signal의 green/red/yellow는 각각 녹색/적색/황색, green_left는 좌회전 신호입니다.
accident_situation에 관찰된 내용을 차량 주어가 분명한 문장으로 합치세요. 각 관찰의 원본 배열 위치를 json_evidence에 기록하세요.
누락된 속성은 미확인입니다. 배열이 비면 accident_situation은 null이고 json_evidence는 빈 배열입니다. prob는 해당 속성의 확신도이며 다른 속성의 근거로 쓰지 마세요.

[그다음 검색 결과와 대조하세요]
관찰과 모순되는 세부 항목은 제외하세요. 남은 항목 중 촬영차의 동작·신호, 상대차의 접근 방향, 진입 순서를 가장 구체적으로 설명하는 항목을 우선하세요. 관찰되지 않은 조건은 미확인으로 두되, 장소나 신호 하나가 빠졌다는 이유만으로 전체 판단을 보류하지 마세요. video_name은 사례 식별자입니다.

[판단 규칙]
1. 한 항목이 다른 항목보다 관찰과 잘 맞고 PDF 기본비율과 차량 역할을 읽을 수 있으면 그 항목을 가장 유력한 예측으로 선택하세요. reason에 선택을 가른 관찰과 남은 가정을 구분해 적으세요. 예를 들어 상대차의 접근 방향은 관찰로 쓸 수 있지만, 도표에만 적힌 상대차의 좌회전을 영상에서 확인했다고 쓰지 마세요.
2. place는 사거리교차로(신호등있음), 사거리교차로(신호등없음), T자형교차로, 회전교차로 중 입력과 청크로 뒷받침되는 값을 쓰세요. 교차로 모양을 구분할 수 없으면 place만 null로 두고 다른 필드는 계속 판단하세요. my_side는 촬영차의 데이터셋 A/B 예측이므로 입력 my_side와 my_side_prob를 우선 참고하세요.
3. 촬영차 동작이 도표의 어느 차량에 해당하는지 찾고, 입력 my_side를 이용해 기본비율을 데이터셋 A/B 순서로 옮기세요. reason에 역할 대응을 적으세요. fault_percent에는 PDF에서 읽은 숫자만 사용하고 합계는 100이어야 합니다.
4. 기본비율로 예측할 수 있으면 status는 base_only, label_rate_A는 fault_percent.A를 기본값으로 한 영상별 추정치입니다. reason에 기본비율을 사용했다고 쓰세요. 관찰과 PDF 수정요소 및 조정값이 영상별 최종비율까지 뒷받침하면 resolved로 두고 해당 값을 label_rate_A에 적으세요.
5. 검색 근거나 관련 관찰이 없거나, 비율 또는 차량 역할을 읽을 수 없거나, 관찰상 동등한 후보들이 서로 다른 A/B 비율을 제시해 선택할 수 없을 때는 insufficient_evidence로 두고 비율만 null로 두세요. 여러 후보가 같은 A/B 기본비율을 지지하면 base_only로 그 공통 비율을 제시하고 도표 식별의 한계는 reason에 적으세요.
6. chart, chart_item, pdf_page, pdf_quote에는 판단에 사용한 도표 번호, 세부 항목, 청크 머리말의 PDF 쪽수, 원문 인용을 쓰세요. printed_page는 청크에서 확인할 수 있을 때만 적으세요. 특정 도표를 선택할 수 없어도 인용 가능한 후보가 있으면 candidate에 chart, pdf_page, pdf_quote, missing_conditions를 기록하세요.
7. 비율을 보류해도 accident_situation과 json_evidence에는 입력 관찰을 남기세요. json_evidence의 형식은 {{"path": ["situation", 0, "value"], "value": "<실제 값>"}}입니다. 설명은 한국어로 작성하세요.

[출력 형식]
다음 키를 가진 JSON 객체 하나를 출력하세요. 각 필드를 독립적으로 채우고, 예측 근거가 없는 필드에만 null을 쓰세요. status는 위 규칙에 따라 하나를 선택하세요.
{{
  "place": null,
  "fault_percent": {{"A": null, "B": null}},
  "label_rate_A": null,
  "my_side": null,
  "status": "<base_only | resolved | insufficient_evidence>",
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
    cases = test_questions if questions is None else questions

    for case in cases[:num_questions]:
        case_input = create_llm_analysis_json(case["input"])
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
            **rag_eval.evaluate_rag(case["answer"], docs, ans, elapsed_sec,
                                    analysis_json=case_input, extraction_method=extraction_method),
            "response_from_llm": response,
            "llm_answer": ans,
            "input": case_input,
            "expected_answer": case["answer"],
            "retrieval_query": query,
            "retrieved_docs": docs
        })
    if results:
        count = len(results)
        print(f"[{name}] 전체 일치 {sum(r['exact_match'] for r in results)}/{count}")
        for field in results[0]["field_matches"]:
            matches = [r["field_matches"][field] for r in results if r["field_matches"][field] is not None]
            print(f"  {field} 일치 {sum(matches)}/{len(matches)}")
    return results


# %% PyMuPDF4LLM 추출본으로 RAG 실행 및 결과 출력
res_4LLMpdf = run_rag_on_splits(
    split_4llm, "PyMuPDF4LLM", num_questions=10, questions=test_questions, extraction_method="pymupdf4llm",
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
    split_vlm, "VLM", num_questions=10, questions=test_questions, extraction_method="vlm",
)
for r in res_vlm:
    print("Q:", json.dumps(r["input"], ensure_ascii=False))
    print("  정답:", json.dumps(r["expected_answer"], ensure_ascii=False))
    print("  검색된 PDF 페이지(순위순):", [d.metadata["page"] + 1 for d in r["retrieved_docs"]])
    print("  LLM 답변:", r["llm_answer"])
    print("  LLM 전체 응답", r["response_from_llm"])
    print()
