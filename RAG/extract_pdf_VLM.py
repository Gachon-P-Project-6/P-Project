from langchain_community.vectorstores import FAISS #벡터 저장소
from langchain_community.embeddings import HuggingFaceEmbeddings #임베딩 모델
from langchain_openai import ChatOpenAI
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
    prompt = (
        "You are a document OCR assistant for educational purposes. "
        "Please extract all visible text, tables, charts, and graphs from this image "
        "and convert them into well-structured Markdown format. "
        "Use | delimiters for Markdown tables. Accurately include all numbers and units. "
        "Output in the same language as the document."
    )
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