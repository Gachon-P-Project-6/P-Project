"""PDF와 분석 JSON을 함께 사용하는 RAG 응답의 구조화된 평가.

evaluate_rag(expected_answer, retrieved_docs, llm_answer, elapsed_sec,
             analysis_json=prediction, type_id=selected_type)

정답은 {"fault_percent": {"A": 70, "B": 30}} 형식이다.
답변은 같은 fault_percent(데이터셋 A/B 기준)에 다음 필드를 추가한다.
- type: 응답에서 적용한 사고 유형 번호
- chart: 적용한 PDF 도표 번호
- pdf_quote: 검색된 해당 도표 청크에서 인용한 문구
- json_evidence: [{"path": ["situation", 0, "signal"], "value": "red"}] 형식의
  관찰값 목록. path는 입력 JSON 루트부터의 키와 배열 인덱스다.

analysis_json은 설명용 예측 객체 또는 그 JSON 문자열이다. type_id가
생략되면 응답 유형이 입력 top3 후보에 포함되는지 검사한다.
"""
import json
import re
from functools import lru_cache
from pathlib import Path


MAPPING_PATH = Path(__file__).resolve().parents[1] / "explanation" / "mapping.json"
TEST_CASES_PATH = Path(__file__).with_name("rag_cases_test.jsonl")
MISSING = object()


@lru_cache(maxsize=4)
def load_expected_answers(path=TEST_CASES_PATH):
    """JSONL의 video_name을 키로 채점용 answer를 조회할 수 있게 한다."""
    answers = {}
    with Path(path).open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                case = json.loads(line)
                name = case["video_name"]
                if name in answers:
                    raise ValueError(f"중복 video_name: {name}")
                answers[name] = case["answer"]
    return answers


def check_accuracy(llm_answer, expected_answer):
    """최종 A/B 과실비율을 당사자별로 비교한다."""
    expected = expected_answer.get("fault_percent")
    if not _valid_rates(expected):
        raise ValueError("정답 fault_percent에는 합계가 100인 A/B 비율이 필요합니다.")

    actual = llm_answer.get("fault_percent")
    if not isinstance(actual, dict) or not actual or actual.keys() - {"A", "B"}:
        return "fail"
    if len(actual) == 2:
        return "exact" if _valid_rates(actual) and actual == expected else "fail"
    actor, value = next(iter(actual.items()))
    return "partial" if type(value) in (int, float) and value == expected[actor] else "fail"


def _valid_rates(rates):
    return (
        isinstance(rates, dict)
        and rates.keys() == {"A", "B"}
        and all(type(value) in (int, float) and 0 <= value <= 100 for value in rates.values())
        and abs(sum(rates.values()) - 100) < 1e-9
    )


def _type_id(value):
    if type(value) in (str, int) and str(value).strip().isdecimal():
        return int(value)
    return None


def _value_at_path(payload, path):
    if not isinstance(path, list) or not path:
        return MISSING
    value = payload
    for part in path:
        if isinstance(value, dict) and isinstance(part, str) and part in value:
            value = value[part]
        elif isinstance(value, list) and type(part) is int and 0 <= part < len(value):
            value = value[part]
        else:
            return MISSING
    return value


def check_grounded(retrieved_docs, llm_answer, analysis_json, type_id, *,
                   extraction_method=None, expected_type=None):
    """도표·인용·페이지 일치와 JSON 관찰값 및 유형 후보를 검사한다."""
    answer_type = _type_id(llm_answer.get("type"))
    candidates = {_type_id(item.get("type")) for item in analysis_json.get("top3") or []}
    type_matched = answer_type is not None and (
        answer_type in candidates if type_id is None else answer_type == type_id
    )
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8")) if MAPPING_PATH.is_file() else {}
    reference = mapping.get(str(expected_type))
    page_offset = {None: None, "pymupdf4llm": 1, "vlm": 0}[extraction_method]
    chart = llm_answer.get("chart")
    expected_chart = reference["chart"] if reference else None
    expected_item = reference.get("item") if reference else None
    chart_matched = expected_chart is not None and chart == expected_chart
    item_matched = expected_item is None or llm_answer.get("chart_item") == expected_item
    raw_quote = llm_answer.get("pdf_quote")
    quote = " ".join(raw_quote.split()) if isinstance(raw_quote, str) else ""
    pdf_evidence = None
    if chart_matched and item_matched and quote:
        chart_pattern = re.compile(rf"(?<![\w-]){re.escape(chart)}(?![\w-])")
        for doc in retrieved_docs:
            page = doc.metadata.get("page")
            if page_offset is not None and (
                type(page) is not int or _type_id(llm_answer.get("pdf_page")) != page + page_offset
            ):
                continue
            content = " ".join(doc.page_content.split())
            if chart_pattern.search(content) and quote in content:
                pdf_evidence = {"chart": chart, "quote": quote, "metadata": doc.metadata}
                break

    claims = llm_answer.get("json_evidence")
    json_evidence = []
    for claim in claims if isinstance(claims, list) else []:
        if not isinstance(claim, dict):
            json_evidence.append({"matched": False})
            continue
        actual = _value_at_path(analysis_json, claim.get("path"))
        expected = claim.get("value", MISSING)
        matched = (
            actual is not MISSING and expected is not MISSING
            and json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
        )
        json_evidence.append({**claim, "matched": matched})

    return {
        "pdf_matched": pdf_evidence is not None,
        "json_matched": bool(json_evidence) and all(item["matched"] for item in json_evidence),
        "type_matched": type_matched,
        "pdf": pdf_evidence,
        "json": json_evidence,
        "input_type": type_id,
        "mapped_chart": expected_chart,
        "mapped_item": expected_item,
        "mapping_available": reference is not None,
        "chart_matched": chart_matched,
        "item_matched": item_matched,
    }


def evaluate_rag(expected_answer, retrieved_docs, llm_answer, elapsed_sec, *,
                 analysis_json, type_id=None, extraction_method=None):
    """정답 유형·과실비율과 응답이 인용한 입력 근거를 각각 채점한다."""
    if isinstance(analysis_json, str):
        analysis_json = json.loads(analysis_json)
    if isinstance(llm_answer, str):
        try:
            llm_answer = json.loads(llm_answer)
        except json.JSONDecodeError:
            llm_answer = None
    valid_json = isinstance(llm_answer, dict)
    answer = llm_answer if valid_json else {}
    expected_type = _type_id(expected_answer.get("type"))
    evidence = check_grounded(
        retrieved_docs, answer, analysis_json, _type_id(type_id),
        extraction_method=extraction_method, expected_type=expected_type,
    )
    type_correct = _type_id(answer.get("type")) == expected_type if expected_type is not None else None
    accuracy = check_accuracy(answer, expected_answer)
    base_rates = answer.get("base_fault_percent")
    exact_match = type_correct is True and accuracy == "exact"
    grounded = evidence["pdf_matched"] and evidence["json_matched"]
    if not exact_match:
        verdict = "답변이 일치하지 않는다"
    elif grounded:
        verdict = "답변이 맞고 근거도 일치한다"
    else:
        verdict = "답변이 맞지만 근거가 일치하지 않는다"
    return {
        "verdict": verdict,
        "valid_json": valid_json,
        "status": answer.get("status"),
        "type_correct": type_correct,
        "accuracy": accuracy,
        "exact_match": exact_match,
        "base_fault_matches_label": (
            base_rates == expected_answer["fault_percent"] if _valid_rates(base_rates) else None
        ),
        "grounded": grounded,
        "grounded_evidence": evidence,
        "elapsed": elapsed_sec,
    }


def evaluate_rag_case(case, retrieved_docs, llm_answer, elapsed_sec, *, extraction_method):
    """dev/test JSONL 한 행의 answer는 채점용으로, input은 근거 확인용으로 사용한다."""
    return evaluate_rag(
        case["answer"], retrieved_docs, llm_answer, elapsed_sec,
        analysis_json=case["input"], extraction_method=extraction_method,
    )


def evaluate_rag_by_video(case_input, retrieved_docs, llm_answer, elapsed_sec, *,
                          extraction_method, test_path=TEST_CASES_PATH):
    """추론에 사용한 input의 video_name으로 테스트 정답을 찾아 채점한다."""
    video_name = case_input["video_name"]
    answers = load_expected_answers(test_path)
    if video_name not in answers:
        raise KeyError(f"테스트 정답을 찾을 수 없는 video_name: {video_name}")
    metrics = evaluate_rag(
        answers[video_name], retrieved_docs, llm_answer, elapsed_sec,
        analysis_json=case_input, extraction_method=extraction_method,
    )
    return {"video_name": video_name, **metrics}
