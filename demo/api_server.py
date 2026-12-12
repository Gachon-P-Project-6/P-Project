# -*- coding: utf-8 -*-
"""
교통사고 과실비율 분석 데모 - 백엔드 (FastAPI)

처리 흐름
    업로드 영상 → (12초 초과 시 사고 시점 앞뒤 5초 추출)
    → M2 VideoModel      (m2_videomae/infer.py) : 사고 유형 확률, 시점(1인칭/3인칭) 헤드
    → M3 SituationModel  (situation/infer.py)   : 상황 단서, 촬영 차량(A/B), 충돌 시점
                                                  (시점은 M2 시점 헤드 값을 받아 정함)
    → 사용자 답 반영     (situation/full_pipeline.py apply_answers) : 내 차 A/B, 보정 확률, 2안
    → M4·M5 RAG          (main.py, RAG/)        : 상황 단서로 인정기준 검색 → LLM 근거 설명
    → 응답 JSON
분석 결과는 서버에 잠깐 보관해서, 사용자가 답만 고쳐 보내면(POST /answer) 영상을 다시 돌리지 않고 다시 판단한다.
M2·M3 모델을 불러오지 못하면 demo/sample/explain_sample.jsonl 의 예시 결과로 응답한다.
RAG를 불러오지 못하거나 답변이 실패하면 근거 칸은 안내 문구로 대신한다.
불러오지 못한 이유는 GET /health 의 load_errors 에서 확인할 수 있다.

실행 (P-Project 폴더에서)
    uvicorn demo.api_server:app --port 8000
    API 문서: http://localhost:8000/docs

모델 파일 (GitHub 미포함, 팀 공유 드라이브)
    m2_videomae/runs/m2_ep20_seed2/best.pt, config.json
    situation/runs/F1/weights/best.pt
    situation/models/
    RAG/.env (OpenAI API 키)
"""
import json
import math
import os
import sys
import tempfile
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import pandas as pd
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile

# ---------------------------------------------------------------- 경로
APP_DIR = Path(__file__).resolve().parent
REPO_ROOT = APP_DIR.parent
SAMPLE_JSONL = APP_DIR / "sample" / "explain_sample.jsonl"
TYPE_TABLE = REPO_ROOT / "data_eval" / "type_table.csv"

os.chdir(REPO_ROOT)
for p in (REPO_ROOT, REPO_ROOT / "situation"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ---------------------------------------------------------------- 설정
M2_SEED = 2                 # m2_ep20 seed 2
TEMPERATURE = None          # 유형 확률 보정 온도. None이면 보정하지 않음
LOW_CONF = 0.3              # 1위 유형 확률이 이보다 낮으면 low_confidence
MAX_UPLOAD_MB = 200
ALLOWED_EXT = {".mp4", ".avi", ".mov"}
CLIP_S = 10.0               # 분석 구간 길이 (사고 시점 앞뒤 5초)
LONG_VIDEO_S = 12.0         # 이보다 길면 사고 시점(center_s) 필요
SHORT_VIDEO_S = 3.0         # 이보다 짧으면 분석하지 않음
UNCLEAR_COLLISION = 0.5     # 충돌 확신도가 이보다 낮으면 '영상으로 판단하기 어려움' 안내
KEEP_RESULTS = 30           # 다시 판단용으로 보관하는 분석 결과 수

app = FastAPI(title="교통사고 과실 분석 API", version="0.3")


# ---------------------------------------------------------------- 예시 결과, 유형표
def _load_samples() -> dict:
    results = {}
    if SAMPLE_JSONL.exists():
        with open(SAMPLE_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    results[row["video_name"]] = row
    return results


def _load_type_table() -> dict:
    if not TYPE_TABLE.exists():
        return {}
    try:
        df = pd.read_csv(TYPE_TABLE, encoding="utf-8-sig")
    except UnicodeDecodeError:
        df = pd.read_csv(TYPE_TABLE, encoding="cp949")
    cols = list(df.columns)
    id_col = next((c for c in cols if "type" in c.lower() or "유형" in c), cols[0])
    place_col = next((c for c in cols if "place" in c.lower() or "장소" in c), None)
    a_col = "a_progress_full" if "a_progress_full" in cols else None
    b_col = "b_progress_full" if "b_progress_full" in cols else None
    table = {}
    for _, r in df.iterrows():
        try:
            tid = int(r[id_col])
        except (ValueError, TypeError):
            continue
        parts = []
        if place_col and pd.notna(r[place_col]):
            parts.append(str(r[place_col]))
        if a_col and pd.notna(r[a_col]):
            parts.append(f"A: {r[a_col]}")
        if b_col and pd.notna(r[b_col]):
            parts.append(f"B: {r[b_col]}")
        table[tid] = " · ".join(parts)
    return table


SAMPLES = _load_samples()
TYPE_DESC = _load_type_table()


# ---------------------------------------------------------------- 모델 (서버 시작 시 1회)
M2_MODEL = None
M3_MODEL = None
LOAD_ERRORS = {}

try:
    from m2_videomae.infer import VideoModel
    M2_MODEL = VideoModel(name="m2_ep20", seed=M2_SEED)
except Exception as e:
    LOAD_ERRORS["m2"] = f"{type(e).__name__}: {e}"

try:
    from infer import SituationModel  # situation/infer.py
    M3_MODEL = SituationModel()
except Exception as e:
    LOAD_ERRORS["m3"] = f"{type(e).__name__}: {e}"

MODE = "model" if (M2_MODEL is not None and M3_MODEL is not None) else "sample"

# 근거 설명 (RAG): 임베딩 모델과 검색 인덱스를 한 번만 준비한다
RAG = None                  # (retriever, format_rag_prompt, llm)
try:
    from main import _load_rag  # main.py
    RAG = _load_rag()
except Exception as e:
    LOAD_ERRORS["rag"] = f"{type(e).__name__}: {e}"

# 사용자 답 반영 (situation/full_pipeline.py, user_side.py)
add_calibrated = apply_answers = questions_json = None
try:
    from full_pipeline import add_calibrated, apply_answers, questions_json
except Exception as e:
    LOAD_ERRORS["user_input"] = f"{type(e).__name__}: {e}"

RESULTS = OrderedDict()     # analysis_id → 사용자 답 반영 전 분석 결과


# ---------------------------------------------------------------- 영상 처리
def probe_video(path: str) -> dict:
    """영상을 열어 fps, 프레임 수, 길이를 확인한다."""
    import cv2
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise HTTPException(400, "영상을 열 수 없어요. 파일이 손상됐거나 지원하지 않는 형식이에요.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    if fps <= 0 or n <= 0:
        raise HTTPException(400, "영상 길이를 읽을 수 없어요. mp4로 다시 저장해서 올려 주세요.")
    return {"fps": fps, "frames": int(n), "duration_s": n / fps}


def cut_clip(src: str, dst: str, center_s: float, info: dict) -> None:
    """center_s 앞뒤 5초를 잘라 dst에 저장한다. 영상 끝에 걸리면 구간을 앞으로 당긴다."""
    import cv2
    fps, total = info["fps"], info["frames"]
    length = int(round(CLIP_S * fps))
    start = max(0, int(round((center_s - CLIP_S / 2) * fps)))
    end = min(total, start + length)
    start = max(0, end - length)

    cap = cv2.VideoCapture(src)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(dst, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    for _ in range(end - start):
        ok, frame = cap.read()
        if not ok:
            break
        out.write(frame)
    cap.release()
    out.release()


# ---------------------------------------------------------------- 분석
def apply_temperature(type_probs: dict, t) -> dict:
    """온도 보정: softmax(log p / T)"""
    if not t:
        return type_probs
    logits = {k: math.log(max(p, 1e-12)) / t for k, p in type_probs.items()}
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    s = sum(exps.values())
    return {k: v / s for k, v in exps.items()}


def extract_details(r2: dict, r3: dict) -> dict:
    sit = r3.get("situation") or {}
    col = sit.get("collision") or {}
    cp = sit.get("counterpart") or {}
    place = (r2.get("head_probs") or {}).get("place") or {}
    top_place = max(place.items(), key=lambda kv: kv[1]) if place else None
    return {
        "collision_frame": col.get("frame"),
        "collision_time_s": col.get("time_s"),
        "collision_confidence": col.get("confidence"),
        "counterpart_found": bool(cp.get("track_id") is not None or cp.get("track_ids")),
        "counterpart_category": cp.get("category"),
        "place_top": top_place[0] if top_place else None,
        "place_top_prob": top_place[1] if top_place else None,
    }


def run_pipeline(video_path: str, video_name: str):
    if MODE != "model":
        return SAMPLES.get(video_name), {}

    r2 = M2_MODEL.run(video_path)
    type_probs = apply_temperature(r2["type_probs"], TEMPERATURE)
    pov_probs = (r2.get("head_probs") or {}).get("pov")
    r3 = M3_MODEL.run(video_path, type_probs=type_probs,
                      viewpoint_probs=pov_probs, name=video_name)
    explain = dict(r3["explain"])
    explain["video_name"] = video_name
    explain["details"] = extract_details(r2, r3)
    if add_calibrated is not None:
        explain = add_calibrated(explain, r2["type_probs"])     # top3[].prob_cal (온도 1.34)
    timing = {"m2": r2.get("timing", {}), "m3": r3.get("timing", {})}
    return explain, timing


RAG_INPUT_KEYS = ("video_name", "my_side", "my_side_prob", "collision_time_s", "viewpoint", "situation")


def _evidence_note(status: str, message: str) -> dict:
    return {"status": status, "chart_id": None, "base_fault": None, "quote": None,
            "explanation": message, "modifiers": [], "source": None}


def make_evidence(raw: dict) -> dict:
    """상황 단서로 인정기준을 검색하고 LLM 답변을 화면 형식으로 바꾼다."""
    if RAG is None:
        return _evidence_note("placeholder", "근거 설명과 아직 연결 전이에요.")
    case = {k: raw.get(k) for k in RAG_INPUT_KEYS}
    facts = case.get("situation") or []
    if not facts:
        return _evidence_note("no_query", "영상에서 확인된 상황 단서가 없어 인정기준을 검색하지 않았어요.")

    retriever, format_rag_prompt, llm = RAG
    t0 = time.perf_counter()
    try:
        query = "\n".join(f.get("text") or f"{f['attr']} {f['value']}" for f in facts)
        docs = retriever.invoke(query)
        answer = json.loads(llm.invoke(format_rag_prompt(case, docs, extraction_method="vlm")).content)
        if not isinstance(answer, dict):
            raise ValueError("RAG 응답이 JSON 객체가 아니에요.")
    except Exception as e:
        return _evidence_note("error", f"근거 설명을 만들지 못했어요. ({type(e).__name__})")

    fp = answer.get("fault_percent") or {}
    base = fp if fp.get("A") is not None and fp.get("B") is not None else None
    page, printed = answer.get("pdf_page"), answer.get("printed_page")
    source = None
    if page:
        source = f"자동차사고 과실비율 인정기준 PDF {page}쪽" + (f" (인쇄 {printed}쪽)" if printed else "")
    return {
        "status": "ok",
        "rag_status": answer.get("status"),          # resolved | base_only | insufficient_evidence
        "chart_id": answer.get("chart"),
        "chart_item": answer.get("chart_item"),
        "base_fault": base,
        "quote": answer.get("pdf_quote"),
        "situation_summary": answer.get("accident_situation"),
        "explanation": answer.get("reason"),
        "candidate": answer.get("candidate"),
        "modifiers": [],
        "source": source,
        "retrieved_pages": [d.metadata.get("page") for d in docs],
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _keep(raw: dict) -> str:
    aid = uuid.uuid4().hex
    RESULTS[aid] = raw
    while len(RESULTS) > KEEP_RESULTS:
        RESULTS.popitem(last=False)
    return aid


def _with_answers(base: dict, answers: dict, side=None) -> dict:
    """사용자 답 반영. side("A"/"B")는 사용자가 유형 설명 두 줄 중 직접 고른 내 차."""
    raw = apply_answers(base, answers or {}) if apply_answers is not None else dict(base)
    if side in ("A", "B") and raw.get("viewpoint") == 1 and raw.get("top3"):
        rate = raw["top3"][0]["rate_A"]
        raw.update(my_side=side, my_side_prob=None, side_source="user_pick",
                   my_fault=rate if side == "A" else 100 - rate)
    return raw


def _video_check(raw: dict) -> dict:
    d = raw.get("details") or {}
    conf = d.get("collision_confidence")
    if conf is not None and conf < UNCLEAR_COLLISION:
        return {"ok": False, "reason": "영상에서 충돌 장면이 뚜렷하게 보이지 않아요. 사고 순간이 담긴 영상인지 확인해 주세요."}
    return {"ok": True, "reason": ""}


def build_response(raw: dict, source: str, timing: dict, t0=None, analysis_id=None) -> dict:
    evidence = make_evidence(raw)
    elapsed = time.perf_counter() - t0 if t0 is not None else 0.0
    top3 = []
    for c in raw["top3"]:
        t = int(c["type"])
        top3.append({
            "type": t,
            "prob": c.get("prob", c.get("score")),
            "prob_cal": c.get("prob_cal"),
            "rate_A": c["rate_A"],
            "desc": TYPE_DESC.get(t),
        })
    alt = raw.get("alternative")
    if alt:
        alt = dict(alt, desc=alt.get("desc") or TYPE_DESC.get(int(alt["type"])))
    first_person = raw.get("viewpoint") == 1
    return {
        "analysis_id": analysis_id,
        "video_name": raw["video_name"],
        "viewpoint": raw.get("viewpoint"),
        "my_side": raw.get("my_side"),
        "my_side_prob": raw.get("my_side_prob"),
        "side_source": raw.get("side_source"),          # user | user_pick | model
        "model_side": raw.get("model_side"),
        "side_check": raw.get("side_check"),            # options(유형 설명 A쪽/B쪽), ask(더 물을 질문)
        "my_fault": raw.get("my_fault"),
        "my_fault_range": raw.get("my_fault_range"),
        "alternative": alt,
        "user_answers": raw.get("user_answers") or {},
        "questions": questions_json() if (questions_json and first_person) else [],
        "top3": top3,
        "low_confidence": (top3[0]["prob"] or 0) < LOW_CONF,
        "low_conf_threshold": LOW_CONF,
        "calibrated": top3[0].get("prob_cal") is not None,
        "collision_time_s": raw.get("collision_time_s"),
        "situation": raw.get("situation", []),
        "video_check": _video_check(raw),
        "evidence": evidence,
        "source": source,                  # "model" | "sample"
        "timing": {"total_s": round(elapsed, 2), **timing},
        "details": raw.get("details"),
    }


# ---------------------------------------------------------------- API
@app.get("/health")
def health():
    return {
        "status": "ok",
        "mode": MODE,
        "m2_loaded": M2_MODEL is not None,
        "m3_loaded": M3_MODEL is not None,
        "rag_loaded": RAG is not None,
        "user_input": apply_answers is not None,
        "load_errors": LOAD_ERRORS,
        "samples": len(SAMPLES),
        "type_table": bool(TYPE_DESC),
        "calibrated": bool(TEMPERATURE),
    }


@app.get("/samples")
def samples():
    return {"videos": list(SAMPLES.keys())}


@app.get("/questions")
def questions():
    return {"questions": questions_json() if questions_json else []}


@app.get("/results/{video_name}")
def result_by_name(video_name: str):
    base = SAMPLES.get(video_name)
    if base is None:
        raise HTTPException(404, f"'{video_name}'의 예시 결과가 없어요.")
    aid = _keep(base)
    return build_response(_with_answers(base, {}), "sample", {}, analysis_id=aid)


@app.post("/analyze")
async def analyze(video: UploadFile = File(...), center_s: float = Form(None), answers: str = Form("")):
    """영상 분석. 12초를 넘는 영상은 center_s(사고 시점, 초)가 필요하다.
    answers: 사용자 답 JSON 문자열 {"my_progress": "left", ...} (questions의 id와 value)"""
    t0 = time.perf_counter()
    try:
        user_answers = json.loads(answers) if answers else {}
    except ValueError:
        raise HTTPException(400, "입력한 상황 정보를 읽지 못했어요.")
    ext = Path(video.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"mp4, avi, mov 영상만 올릴 수 있어요. (받은 파일: {ext or '확장자 없음'})")
    data = await video.read()
    if len(data) == 0:
        raise HTTPException(400, "빈 파일이에요.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"{MAX_UPLOAD_MB}MB보다 큰 영상은 올릴 수 없어요.")

    video_name = Path(video.filename).stem
    tmp_files = []
    try:
        fd, src = tempfile.mkstemp(suffix=ext)
        tmp_files.append(src)
        with os.fdopen(fd, "wb") as f:
            f.write(data)

        info = probe_video(src)
        if info["duration_s"] < SHORT_VIDEO_S:
            raise HTTPException(400, f"영상이 너무 짧아요 ({info['duration_s']:.1f}초). 사고 앞뒤가 담긴 영상을 올려 주세요.")

        path = src
        if info["duration_s"] > LONG_VIDEO_S:
            if center_s is None:
                raise HTTPException(422, {"code": "need_center", "duration_s": round(info["duration_s"], 1),
                                          "message": "10초보다 긴 영상이에요. 사고가 난 시점을 골라 주세요."})
            if not 0 <= center_s <= info["duration_s"]:
                raise HTTPException(400, "사고 시점이 영상 길이를 벗어났어요.")
            fd2, clip = tempfile.mkstemp(suffix=".mp4")
            os.close(fd2)
            tmp_files.append(clip)
            cut_clip(src, clip, center_s, info)
            path = clip

        raw, timing = run_pipeline(path, video_name)
    finally:
        for p in tmp_files:
            try:
                os.remove(p)
            except OSError:
                pass

    if raw is None:
        raise HTTPException(404, f"'{video_name}'의 결과가 없어요. 모델이 연결되지 않아 예시 영상만 분석할 수 있어요.")
    aid = _keep(raw)
    return build_response(_with_answers(raw, user_answers), MODE, timing, t0, analysis_id=aid)


@app.post("/answer")
def answer(payload: dict = Body(...)):
    """영상을 다시 분석하지 않고 사용자 답으로 다시 판단한다.
    payload: {"analysis_id": ..., "answers": {...}, "side": "A"|"B"(선택), "source": "model"|"sample"}"""
    t0 = time.perf_counter()
    base = RESULTS.get(payload.get("analysis_id") or "")
    if base is None:
        raise HTTPException(404, "분석 결과가 만료됐어요. 영상을 다시 분석해 주세요.")
    raw = _with_answers(base, payload.get("answers") or {}, payload.get("side"))
    return build_response(raw, payload.get("source") or MODE, {}, t0, analysis_id=payload.get("analysis_id"))