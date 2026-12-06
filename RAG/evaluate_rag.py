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
생략되면 explanation/lookup.py와 동일하게 top3[0].type을 사용한다.
"""
import json
import re
from pathlib import Path


MAPPING_PATH = Path(__file__).resolve().parents[1] / "explanation" / "mapping.json"
MISSING = object()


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


def check_grounded(retrieved_docs, llm_answer, analysis_json, type_id):
    """도표 인용, JSON 관찰값, 입력 유형 일치를 개별 검사한다."""
    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    reference = mapping.get(str(type_id))
    chart = llm_answer.get("chart")
    raw_quote = llm_answer.get("pdf_quote")
    quote = " ".join(raw_quote.split()) if isinstance(raw_quote, str) else ""
    pdf_evidence = None
    if isinstance(chart, str) and chart and quote and (reference is None or reference["chart"] == chart):
        chart_pattern = re.compile(rf"(?<![\w-]){re.escape(chart)}(?![\w-])")
        for doc in retrieved_docs:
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
        "type_matched": type_id is not None and _type_id(llm_answer.get("type")) == type_id,
        "pdf": pdf_evidence,
        "json": json_evidence,
        "input_type": type_id,
        "mapped_chart": reference["chart"] if reference else None,
    }


def evaluate_rag(expected_answer, retrieved_docs, llm_answer, elapsed_sec, *,
                 analysis_json, type_id=None):
    if isinstance(analysis_json, str):
        analysis_json = json.loads(analysis_json)
    if type_id is None:
        candidates = analysis_json.get("top3") or []
        type_id = candidates[0].get("type") if candidates else None
    evidence = check_grounded(retrieved_docs, llm_answer, analysis_json, _type_id(type_id))
    return {
        "accuracy": check_accuracy(llm_answer, expected_answer),
        "grounded": all(evidence[key] for key in ("pdf_matched", "json_matched", "type_matched")),
        "grounded_evidence": evidence,
        "elapsed": elapsed_sec,
    }
