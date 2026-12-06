# %%
import os
import time
import pickle
from typing import Optional, List

from langchain_community.document_loaders import PyMuPDFLoader #Pdf 텍스트 로더
from langchain_pymupdf4llm import PyMuPDF4LLMLoader #LLM 친화적 pdf 로더
from langchain_core.documents import Document #문서 객체
from langchain_text_splitters import RecursiveCharacterTextSplitter # 문서 청크 분할기
from langchain_community.vectorstores import FAISS #벡터 저장소
from langchain_community.embeddings import HuggingFaceEmbeddings #임베딩 모델
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()

pdf_path = os.getenv("PDF_PATH")


# %%
## LLM 친화적 loader를 사용하여 PDF 추출

loader_4llm = PyMuPDF4LLMLoader(pdf_path)
docs_4llm = loader_4llm.load()

print(f"PyMuPDF4LLMLoader: {len(docs_4llm)} documents loaded.")

# %%
## VLM을 사용하여 PDF 추출

import fitz
import base64
from langchain_core.messages import HumanMessage

#PDF 각 페이지를 이미지화 
def pdf_to_images(pdf_path: str, max_pages: Optional[int] = None, start_page: int = 0) -> List[tuple]:
    doc =  fitz.open(pdf_path)
    images = []
    end = min(start_page + (max_pages or len(doc)), len(doc))
    for i in range(start_page, end):
        page = doc[i]
        pix = page.get_pixmap(dpi=200)  
        images.append((i + 1, pix.tobytes("png")))  # Store page number and base64 image
    doc.close()
    return images

# 페이지 이미지를 VLM에 보내 텍스트/표/차트 등을 md로 추출하는 함수
def vlm_extract_page(image_bytes: bytes, llm, page_num: int) -> str:
    b64 = base64.standard_b64encode(image_bytes).decode("utf-8") # 이미지 -> 문자열
    prompt = f"""자동차사고 과실비율 인정기준의 페이지 이미지 한 장을 검색·인용 가능한 Markdown으로 전사하세요.
이 작업의 범위는 근거 추출입니다. 개별 사고에 기준을 적용하거나 과실비율을 계산하지 마세요.

- 첫 줄은 `# PDF {page_num}쪽`으로 쓰고, 이미지에 인쇄된 쪽수가 판독되면 바로 아래에 `인쇄 쪽수: <원문 쪽수>`를 적으세요.
- 사고유형별로 원문의 도표 번호와 제목을 같은 소제목에 쓰고, 해당 유형의 A/B(또는 원문의 당사자 기호) 정의, 표, 그림, 본문, 각주를 그 아래에 배치하세요. 유형이 여러 개면 서로 섞지 마세요. 목차나 일반 설명 페이지는 원문의 제목과 문서 구조를 따르세요.
- 사고상황, 기본 과실비율 해설, 수정요소 해설, 법령·판례 인용, 예외와 각주를 원문의 한국어 문구와 번호로 보존하세요. 각주는 해당 표나 문단 가까이에 두고 연결 기호를 유지하세요.
- 기본 과실비율과 과실비율 조정 예시를 각각 Markdown 표로 옮기세요. 원문에서 기본비율이 여러 조건으로 나뉘면 조건마다 한 행으로 기록하세요. 조정표에는 원문 항목과 A/B 등 당사자별 열을 두고, 숫자·부호·범위·단위와 값이 속한 열을 그대로 유지하세요. 병합 셀의 조건은 적용되는 행에 반복하고, 원문의 빈 셀은 비워 두세요. 한쪽 조정값에서 상대방 값을 유추하지 마세요.
- 사고 도식의 글자와 당사자 표기를 전사하고, 그림에서 명확히 확인되는 진행 방향, 차로·교차로, 신호·표지, 충돌 위치는 `도식 관찰`에 짧게 기록하세요. 그림만으로 확인할 수 없는 행동이나 사고 경위는 추론하지 마세요.
- 판독이 어려운 부분은 해당 위치에 `[판독 불가]`로 표시하세요. 다른 페이지의 내용이나 누락된 수치·조건을 보완하지 마세요.

Markdown 본문만 출력하고 코드 블록으로 감싸지 마세요.
"""
    msg = HumanMessage(content=[
        {"type": "text", "text": prompt}, # 프롬프트 전달
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}, # 이미지 base64로 변환한거 전달
        },
    ])
    resp = llm.invoke([msg]) # 멀티머달 LLM 호출
    return resp.content if hasattr(resp, "content") else str(resp) # 응답 본문만 문자열로 변환

def load_pdf_with_vlm(pdf_path: str, max_page: Optional[int] = None, start_page: int = 0, model: str = "gpt-4o"):
    llm = ChatOpenAI(model=model, temperature=0) # LLM 초기화
    images = pdf_to_images(pdf_path, max_page, start_page) # PDF -> 이미지
    docs = []
    for page_num, image_bytes in images: # 각 페이지 이미지애 대해 변환
        text = vlm_extract_page(image_bytes, llm, page_num) # 이미지 -> 텍스트 추출
        docs.append(Document(page_content=text, metadata={"page": page_num})) # 문서 객체로 저장
    return docs


start_time = time.time()
docs_vim = load_pdf_with_vlm(pdf_path, max_page=None)
elapsed = time.time() - start_time
print(f"VLM : {len(docs_vim)} documents loaded in {elapsed:.2f} seconds.")

# %%
# 추론 결과 비교
page_idx = 24
page_num = page_idx + 1
char_limit = 800

vlm_doc = next((doc for doc in docs_vim if doc.metadata.get("page") == page_num), None)
results = [
    ("PyMuPDF4LLMLoader", docs_4llm[page_idx], True),
    ("[VLM] GPT-4o", vlm_doc, True),
]

for label, doc, check_table in results:
    print("\n" + "=" * 80)
    print(f"{label} - 페이지 {page_num} 추출 결과 (앞 {char_limit}자)")
    print("=" * 80)
    if doc is None:
        print(f"VLM 결과에 {page_num}페이지가 없습니다.")
        continue

    content = doc.page_content
    print(content[:char_limit])
    if check_table:
        has_pipe = "예" if "|" in content else "아니오"
        print(f"\nMarkdown 테이블 구분자 포함: {has_pipe}")

# %%
# vlm 추출 결과물 저장
from pathlib import Path

output_path = Path(pdf_path).with_name("vlm_extracted.md")
markdown = "\n\n---\n\n".join(doc.page_content for doc in docs_vim)
output_path.write_text(markdown, encoding="utf-8")

print(f"{len(docs_vim)}페이지 저장 완료 → {output_path}")

# %%
# 청크 생성
text_spliter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=[" "],
    length_function=len,
)

split_4llm = text_spliter.split_documents(docs_4llm)
split_vlm = text_spliter.split_documents(docs_vim) if docs_vim else []

print(f"PyMuPDF4LLMLoader: {len(split_4llm)} chunks created.")
print(f"[VLM] GPT-4o: {len(split_vlm)} chunks created.")


# %% llm 입력 json 생성
import csv
import json
from functools import lru_cache


@lru_cache(maxsize=1)
def _load_type_references():
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    rag_dir = script_dir if script_dir.name == "RAG" else script_dir / "RAG"
    with (rag_dir / "mapping.json").open(encoding="utf-8") as source:
        mapping = json.load(source)
    with (rag_dir.parent / "data_eval" / "type_table.csv").open(encoding="utf-8-sig") as source:
        type_table = {row["type"]: row for row in csv.DictReader(source)}
    return mapping, type_table

# type_table과 pdf의 사건 번호를 Mapping 하여 json 수정
def type_mapping_pdf_type(type_id: int) -> dict:
    mapping, type_table = _load_type_references() # 파일 불러오기
    key = str(type_id)
    reference = mapping.get(key)
    if reference and reference.get("chart"):
        return {"pdf_reference": {
            "chart": reference["chart"],
            "chart_item": reference.get("item"),
            "pdf_page": reference.get("pdf_page"),
            "dataset_to_chart_actor": reference.get("dataset_to_chart_actor"),
            "conditions": reference.get("conditions"),
        }}

    row = type_table.get(key)
    if row is None:
        return {"type_table_context": None}
    return {"type_table_context": {
        "object_section": row["object_section"],
        "place_text": row["place_text"],
        "feature_text": row["feature_text"],
        "a_progress_text": row.get("a_progress_full") or row["a_progress_text"],
        "b_progress_text": row.get("b_progress_full") or row["b_progress_text"],
    }}

# llm 입력 JSON 생성. top3 후보에 pdf_reference 또는 type_table_context를 추가  
def create_llm_analysis_json(case_input: dict) -> dict:
     return {key: value for key, value in case_input.items() if key != "top3"}
    # return {
    #     **case_input,
    #     "top3": [
    #         {**candidate, **type_mapping_pdf_type(candidate["type"])}
    #         for candidate in case_input.get("top3") or []
    #     ],
    # }


# %%
import json

llm = ChatOpenAI(model="gpt-4o", temperature=0)
RAG_PROMPT = """영상·상황분석 결과를 공식 PDF의 사고 도표와 대조하고, 적용할 수 있는 도표와 과실비율을 답하세요.

[영상·상황분석 입력]
이 JSON의 필드는 video_name, viewpoint, my_side, my_side_prob, my_fault,
collision_time_s, situation입니다. 영상 이름이나 시점 정보로 사고 조건을 추측하지 마세요.
{analysis_json}

[PDF 검색 결과]
각 청크 앞의 [PDF 페이지 번호: …]는 검색된 본문의 출처입니다.
{context}

[판단 규칙]
1. situation의 attr과 value를 읽어 신호, 진행 방향, 진입 순서 등 어떤 관찰값이 있는지 확인하세요. prob는 각 관찰값의 모델 신뢰도이고, text는 설명입니다. 없는 관찰값은 미확인으로 두세요. my_side와 my_side_prob는 촬영 차량의 데이터셋 A/B 예측과 그 신뢰도입니다. my_fault는 영상 모델의 예측이므로 공식 비율 산정에 사용하지 마세요.
2. PDF 검색 결과에서 관찰값과 적용 조건이 맞는 도표를 찾으세요. 도표가 정해지면 chart와 chart_item에 도표 번호와 세부 항목을 쓰고, accident_situation에는 확인한 사고 상황을 요약하세요. 조건이 다른 도표가 여럿 남으면 적용 도표를 보류하고 reason에 구분에 필요한 정보를 적으세요.
3. 출력 pdf_page에는 근거로 인용한 청크 머리말의 PDF 페이지 번호를 적으세요. 번호가 확인되지 않으면 null로 두세요. printed_page는 같은 출처에서 확인한 인쇄 쪽수입니다. pdf_quote에는 적용 조건이나 기본비율을 뒷받침하는 원문 문구를 그대로 옮기세요.
4. 과실비율은 PDF 도표에 기록된 값으로 판단하세요. 도표 A/B와 입력의 A/B 대응이 확인되면 입력 A/B 순서로 반환하세요. 대응을 확인할 수 없으면 비율 값은 null로 두고 reason에 이유를 적으세요. 수정요소는 입력에서 적용 사실이 확인되고 PDF에 조정값이 명시된 경우에만 반영하세요.
5. 최종비율까지 근거가 있으면 status는 "resolved", 기본비율만 확인되면 "base_only", 기본비율까지 확인할 근거가 부족하면 "insufficient_evidence"입니다. base_only에서는 fault_percent의 A와 B를 null로 두세요.

한국어 설명을 담은 다음 스키마의 JSON 객체 하나만 출력하세요. 아래 값은 형식 예시이며 실제 판단에 맞게 채우세요.
{{
  "status": "resolved 또는 base_only 또는 insufficient_evidence",
  "chart": null,
  "chart_item": null,
  "pdf_page": null,
  "printed_page": null,
  "accident_situation": null,
  "base_fault_percent": {{"A": null, "B": null}},
  "fault_percent": {{"A": null, "B": null}},
  "pdf_quote": null,
  "json_evidence": [],
  "reason": ""
}}

chart_item은 적용한 세부 항목(예: "가", "나")이 확인될 때만 채우세요.
json_evidence에는 실제 입력에서 사용한 값만 {{"path": ["situation", 0, "value"], "value": "<실제 입력값>"}} 형식으로 기록하세요.
base_fault_percent는 기본비율, fault_percent는 최종비율입니다. 각 비율의 A와 B는 확인되면 합계가 100인 숫자로 쓰고, 확인되지 않으면 둘 다 null로 두세요.
"""


def format_rag_prompt(case_input, retrieved_docs, *, extraction_method):
    """JSONL의 input 객체와 검색된 PDF 청크를 LLM 프롬프트로 구성한다."""
    page_offset = {"pymupdf4llm": 1, "vlm": 0}[extraction_method]
    sections = []
    for doc in retrieved_docs:
        page = doc.metadata.get("page")
        pdf_page = page + page_offset if isinstance(page, int) else "확인 불가"
        sections.append(f"[PDF 페이지 번호: {pdf_page}]\n{doc.page_content}")

    return RAG_PROMPT.format(
        analysis_json=json.dumps(create_llm_analysis_json(case_input), ensure_ascii=False),
        context="\n\n---\n\n".join(sections) or "(검색 결과 없음)",
    )

# %%
# RAG 평가. case_input의 video_name으로 테스트 정답을 조회한다.
try:
    from RAG.evaluate_rag import evaluate_rag, evaluate_rag_by_video, evaluate_rag_case
except ModuleNotFoundError as exc:
    if exc.name != "RAG":
        raise
    from evaluate_rag import evaluate_rag, evaluate_rag_by_video, evaluate_rag_case

# metrics = evaluate_rag_by_video(
#     case_input, retrieved_docs, response.content, elapsed_sec, extraction_method="vlm"
# )


# %%
# 임베딩 모델 생성
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

TOP_K = 5 
