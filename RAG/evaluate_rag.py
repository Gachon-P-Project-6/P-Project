"""사고 장소, A/B 과실비율, 영상별 A 비율, 촬영 차량과 인용 근거를 평가한다."""
import json
import re
from functools import lru_cache
from pathlib import Path


TEST_CASES_PATH = Path(__file__).with_name("rag_cases_test.jsonl")
MISSING = object()


def comparison_answer(answer):
    """평가에 사용하는 네 필드만 뽑는다."""
    return {key: answer.get(key) for key in ("place", "fault_percent", "label_rate_A", "my_side")}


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
                answers[name] = comparison_answer(case["answer"])
    return answers


def check_accuracy(llm_answer, expected_answer):
    """예측한 A/B 과실비율을 정답의 fault_percent와 당사자별로 비교한다."""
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


def _page_number(value):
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


def check_grounded(retrieved_docs, llm_answer, analysis_json, *, extraction_method=None):
    """인용한 도표와 문구가 해당 PDF 청크에 있고 관찰값이 분석 입력에 있는지 검사한다."""
    page_offset = {None: None, "pymupdf4llm": 1, "vlm": 0}[extraction_method]
    chart = llm_answer.get("chart")
    item = llm_answer.get("chart_item")
    raw_quote = llm_answer.get("pdf_quote")
    quote = " ".join(raw_quote.split()) if isinstance(raw_quote, str) else ""
    pdf_evidence = None
    if isinstance(chart, str) and chart.strip() and quote:
        chart_pattern = re.compile(rf"(?<![\w-]){re.escape(chart)}(?![\w-])")
        for doc in retrieved_docs:
            page = doc.metadata.get("page")
            if page_offset is not None and (
                type(page) is not int or _page_number(llm_answer.get("pdf_page")) != page + page_offset
            ):
                continue
            content = " ".join(doc.page_content.split())
            item_found = item is None or (
                isinstance(item, str) and bool(item.strip())
                and re.search(rf"(?<![\w]){re.escape(item)}(?![\w])", content)
            )
            if chart_pattern.search(content) and item_found and quote in content:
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
        "pdf": pdf_evidence,
        "json": json_evidence,
    }


def evaluate_rag(expected_answer, retrieved_docs, llm_answer, elapsed_sec, *,
                 analysis_json, extraction_method=None):
    """정답 필드와 응답이 인용한 근거를 각각 채점한다."""
    if isinstance(analysis_json, str):
        analysis_json = json.loads(analysis_json)
    if isinstance(llm_answer, str):
        text = llm_answer.strip()
        lines = text.splitlines()
        if (len(lines) >= 3 and lines[0].rstrip().lower() in ("```", "```json")
                and lines[-1].strip() == "```"):
            text = "\n".join(lines[1:-1])
        try:
            llm_answer = json.loads(text)
        except json.JSONDecodeError:
            llm_answer = None
    valid_json = isinstance(llm_answer, dict)
    answer = dict(llm_answer) if valid_json else {}
    evidence = check_grounded(
        retrieved_docs, answer, analysis_json, extraction_method=extraction_method,
    )
    candidate = answer.get("candidate")
    candidate_pdf_matched = None
    if isinstance(candidate, dict):
        candidate_pdf_matched = check_grounded(
            retrieved_docs, candidate, analysis_json, extraction_method=extraction_method,
        )["pdf_matched"]
    accuracy = check_accuracy(answer, expected_answer)
    base_rates = answer.get("base_fault_percent")
    if "base_fault_percent" not in answer and "label_rate_A" in answer:
        base_rates = answer.get("fault_percent")
    rate_a = answer.get("label_rate_A")
    side = expected_answer.get("my_side")
    field_matches = {
        "place": answer.get("place") == expected_answer["place"] if expected_answer.get("place") else None,
        "fault_percent": accuracy == "exact",
        "label_rate_A": (
            type(rate_a) in (int, float) and rate_a == expected_answer["label_rate_A"]
            if expected_answer.get("label_rate_A") is not None else None
        ),
        "my_side": answer.get("my_side") == side if side in ("A", "B") else None,
    }
    exact_match = all(match for match in field_matches.values() if match is not None)
    grounded = evidence["pdf_matched"] and evidence["json_matched"]
    if not exact_match:
        verdict = "답변이 일치하지 않는다"
    elif grounded:
        verdict = "답변이 맞고 근거도 일치한다"
    else:
        verdict = "답변이 맞지만 근거가 일치하지 않는다"
    return {
        "predicted_answer": comparison_answer(answer),
        "field_matches": field_matches,
        "verdict": verdict,
        "valid_json": valid_json,
        "status": answer.get("status"),
        "accuracy": accuracy,
        "exact_match": exact_match,
        "base_fault_matches_label": (
            base_rates == expected_answer["fault_percent"] if _valid_rates(base_rates) else None
        ),
        "grounded": grounded,
        "grounded_evidence": evidence,
        "candidate_pdf_matched": candidate_pdf_matched,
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
