# %%
import os
import time
from pathlib import Path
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
        docs.append(Document(page_content=text, metadata={"source": str(pdf_path), "page": page_num}))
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
# 청크 생성
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    separators=["\n\n", "\n", " ", ""],
    length_function=len,
)

split_4llm = text_splitter.split_documents(docs_4llm)
split_vlm = text_splitter.split_documents(docs_vim)

print(f"PyMuPDF4LLMLoader: {len(split_4llm)} chunks created.")
print(f"[VLM] GPT-4o: {len(split_vlm)} chunks created.")


# %%
# 임베딩 모델 생성
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

TOP_K = 5 

# %%
# 같은 모델로 두 추출 결과를 임베딩하고 별도 FAISS 인덱스로 저장
def build_pdf_index(chunks, embeddings, *, extraction_method, index_dir):
    documents = [
        Document(
            page_content=chunk.page_content,
            metadata={**chunk.metadata, "extraction_method": extraction_method},
        )
        for chunk in chunks
        if chunk.page_content.strip()
    ]
    if not documents:
        return None

    index = FAISS.from_documents(documents, embeddings)
    index.save_local(str(index_dir))
    return index


def load_local_pdf_index(index_dir, embeddings):
    """이 스크립트로 직접 생성한 신뢰할 수 있는 인덱스를 다시 연다."""
    return FAISS.load_local(
        str(index_dir), embeddings, allow_dangerous_deserialization=True
    )


# IDE 인터랙티브 셀에서도 작업 디렉터리의 영향을 받지 않도록 PDF 옆에 저장
index_root = Path(pdf_path).resolve().parent / "faiss_indexes"
pdf_indexes = {}
for method, chunks in (("pymupdf4llm", split_4llm), ("vlm", split_vlm)):
    index = build_pdf_index(
        chunks, embeddings, extraction_method=method, index_dir=index_root / method
    )
    if index is not None:
        pdf_indexes[method] = index
        print(f"{method}: FAISS 인덱스 저장 완료 ({index_root / method})")


def retrieve_pdf_evidence(index, query, *, k=TOP_K):
    """상황·영상 분석의 관찰값과 사고 유형으로 구성한 질의에서 PDF 근거를 검색한다."""
    return index.similarity_search(query, k=k)

# %%
llm = ChatOpenAI(model="gpt-4o", temperature=0)
RAG_PROMPT = """다음 맥락을 바탕으로 질문에 답하세요. 맥락에 없는 내용은 추측하지 마세요.

맥락:
{context}
질문:
{question}
답변:"""

# %%
