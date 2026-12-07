# -*- coding: utf-8 -*-
"""
교통사고 과실비율 분석 데모 - 화면 (Streamlit)

분석은 백엔드(demo/api_server.py)에 요청한다. 백엔드를 먼저 실행해야 한다.

실행 (P-Project 폴더에서, 터미널 2개)
    터미널(서버)    uvicorn demo.api_server:app --port 8000
    터미널(웹)      streamlit run demo/WebDemo_1.py
"""
import os
import subprocess
import tempfile

import pandas as pd
import requests
import streamlit as st

API_URL = "http://localhost:8000"
SIDE_LOW = 0.7              # 촬영 차량(A/B) 판정 확신도가 이보다 낮으면 선택 버튼을 바로 표시

SITUATION_LABELS = {
    "my_signal": "내 차 신호",
    "my_entry": "진입 순서",
    "other_direction": "상대 차 방향",
    "my_progress": "내 차 진행",
}
SOURCE_NOTE = "이 결과물은 한국지능정보사회진흥원의 AI Hub 교통사고 영상 데이터를 활용하였습니다."
PRIVACY_NOTE = ("영상에는 번호판, 얼굴 같은 개인정보가 담길 수 있어요. 업로드 된 영상은 분석이 끝나면 "
                "바로 삭제돼요. 분석결과는 참고용이며 법적 효력이 없어요.")
OFF_MSG = "백엔드가 꺼져 있어요. P-Project 폴더에서 `uvicorn demo.api_server:app --port 8000`을 먼저 실행해 주세요."


# ---------------------------------------------------------------- 백엔드 요청
def _detail(r):
    try:
        return r.json().get("detail", f"오류 {r.status_code}")
    except ValueError:
        return f"오류 {r.status_code}"


def api_get(path: str):
    """(결과, None) 또는 (None, 에러)"""
    try:
        r = requests.get(f"{API_URL}{path}", timeout=10)
    except requests.ConnectionError:
        return None, OFF_MSG
    return (r.json(), None) if r.status_code == 200 else (None, _detail(r))


def api_analyze(file_name: str, data: bytes, center_s=None):
    """영상 분석 요청. 에러는 문장 또는 {"code": ...}"""
    form = {} if center_s is None else {"center_s": str(center_s)}
    try:
        r = requests.post(f"{API_URL}/analyze",
                          files={"video": (file_name, data, "video/mp4")},
                          data=form, timeout=300)
    except requests.ConnectionError:
        return None, OFF_MSG
    return (r.json(), None) if r.status_code == 200 else (None, _detail(r))


# ---------------------------------------------------------------- 재생용 변환
@st.cache_data(show_spinner=False, max_entries=5)
def to_browser_video(data: bytes):
    """브라우저 재생용 H.264 mp4로 변환 (분석에는 원본 사용). 실패하면 None."""
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None
    src_fd, src = tempfile.mkstemp(suffix=".mp4")
    dst_fd, dst = tempfile.mkstemp(suffix=".mp4")
    os.close(dst_fd)
    try:
        with os.fdopen(src_fd, "wb") as f:
            f.write(data)
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", src,
               "-vf", "scale=-2:720", "-c:v", "libx264", "-preset", "veryfast",
               "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", dst]
        subprocess.run(cmd, check=True, timeout=120)
        with open(dst, "rb") as f:
            return f.read()
    except Exception:
        return None
    finally:
        for p in (src, dst):
            try:
                os.remove(p)
            except OSError:
                pass


def to_my_fault(rate_a, side):
    """A의 기본과실 → 내 차 기준 과실"""
    if side == "A":
        return rate_a
    if side == "B":
        return 100 - rate_a
    return None


# ---------------------------------------------------------------- 결과 화면
def show_fault(res: dict):
    st.markdown("#### 예상 과실비율")
    top1 = res["top3"][0]
    side = None

    if res.get("viewpoint") == 1:
        pred, prob = res.get("my_side"), res.get("my_side_prob")
        options = ["A", "B"]
        default = options.index(pred) if pred in options else 0
        label = "내 차(블랙박스를 찍은 차)는"
        if prob is None or prob < SIDE_LOW:
            msg = (f"내 차가 {pred}차라고 판단했지만 확신도가 {prob:.0%}로 낮아요. "
                   if prob is not None else "내 차가 A인지 B인지 판단하지 못했어요. ")
            st.warning(msg + "아래에서 직접 고를 수 있어요.")
            side = st.radio(label, options, index=default, horizontal=True,
                            format_func=lambda s: f"{s}차", key="side_pick")
        else:
            st.caption(f"내 차 = {pred}차로 판단 (판정 신뢰도 {prob:.0%})")
            with st.expander("내 차가 다르면 바꾸기"):
                side = st.radio(label, options, index=default, horizontal=True,
                                format_func=lambda s: f"{s}차", key="side_pick")

    c1, c2 = st.columns(2)
    if side is not None:
        mine = to_my_fault(top1["rate_A"], side)
        c1.metric("내 과실", f"{mine:g}")
        c2.metric("상대 과실", f"{100 - mine:g}")
    else:
        c1.metric("A차 과실", f"{top1['rate_A']:g}")
        c2.metric("B차 과실", f"{100 - top1['rate_A']:g}")
        st.caption("3인칭 영상이라 어느 쪽이 내 차인지 정하지 않았어요.")

    if res.get("low_confidence"):
        rates = [to_my_fault(c["rate_A"], side) if side else c["rate_A"] for c in res["top3"]]
        who = "내 과실" if side else "A차 과실"
        st.warning(
            f"모델의 확신이 낮아요 (1위 유형 {top1['prob']:.0%}). "
            f"후보 유형에 따라 {who}이 {min(rates):g}~{max(rates):g} 사이일 수 있어요."
        )
    return side


def show_top3(res: dict, side):
    st.markdown("#### 후보 사고 유형")
    rows = []
    for rank, c in enumerate(res["top3"], start=1):
        mine = to_my_fault(c["rate_A"], side)
        rows.append({
            "순위": rank,
            "유형": f"{c['type']}번",
            "설명": c.get("desc") or "(유형 설명 없음)",
            "확률": f"{c['prob']:.1%}",
            "기본과실(A:B)": f"{c['rate_A']:g} : {100 - c['rate_A']:g}",
            "내 과실": "-" if mine is None else f"{mine:g}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if not res.get("calibrated"):
        st.caption("확률은 아직 보정 전 값이라 실제보다 높게 나올 수 있어요.")


def show_situation(res: dict):
    st.markdown("#### 판단 단서")
    if res.get("viewpoint") != 1:
        st.info("3인칭 영상이라 신호·진입 순서 같은 상황 단서를 뽑지 않았어요.")
        return
    found = {s["attr"]: s for s in res.get("situation", []) if s.get("value") != "unknown"}
    for attr, label in SITUATION_LABELS.items():
        s = found.get(attr)
        if s:
            st.markdown(f"- **{label}**: {s['text']}  `{s['prob']:.0%}`")
        else:
            st.markdown(f"- **{label}**: 확인 불가")


def show_timeline(res: dict, has_video: bool):
    st.markdown("#### 사고 타임라인")
    t = res.get("collision_time_s")
    if t is None:
        st.info("충돌 시점을 찾지 못했어요.")
        return
    pct = max(0.0, min(100.0, t / 10 * 100))  # 10초 구간 기준
    st.markdown(
        f"""
<div style="position:relative;height:28px;margin:8px 0 4px;">
  <div style="position:absolute;top:12px;left:0;right:0;height:4px;background:#d0d5dd;border-radius:2px;"></div>
  <div style="position:absolute;top:4px;left:calc({pct}% - 10px);width:20px;height:20px;border-radius:50%;background:#e5484d;"></div>
</div>
<div style="display:flex;justify-content:space-between;font-size:12px;color:#888;">
  <span>0초</span><span>충돌 {t:g}초</span><span>10초</span>
</div>
""",
        unsafe_allow_html=True,
    )
    if has_video and st.session_state.get("center_s") is None:
        if st.button(f"충돌 시점({t:g}초)부터 다시 보기"):
            st.session_state["start_time"] = max(0, int(t) - 1)
            st.rerun()


def show_details(res: dict):
    d = res.get("details")
    with st.expander("분석 세부 정보"):
        if not d:
            st.caption("모델로 분석한 영상에서만 볼 수 있어요.")
            return
        t, conf = d.get("collision_time_s"), d.get("collision_confidence")
        st.markdown(
            f"- **충돌 시점**: {'없음' if t is None else f'{t:g}초'}\n"
            f"- **충돌 확신도**: {'없음' if conf is None else f'{conf:.0%}'}\n"
            f"- **상대 차량 검출**: {'있음' if d.get('counterpart_found') else '없음'}"
        )


RAG_STATUS = {
    "resolved": "영상별 최종 과실까지 확인",
    "base_only": "기본과실까지 확인",
    "insufficient_evidence": "근거 부족으로 판단 보류",
}


def _one_line(text) -> str:
    return " ".join(str(text).split())


def show_evidence(res: dict):
    st.markdown("#### 근거 조항")
    ev = res.get("evidence") or {}
    if ev.get("status") != "ok":
        st.caption(ev.get("explanation") or "근거 설명과 아직 연결 전이에요.")
        return

    rs = ev.get("rag_status")
    if rs:
        st.markdown(f"`{RAG_STATUS.get(rs, rs)}`")
    chart = ev.get("chart_id")
    if ev.get("chart_item"):
        chart = f"{chart} · {ev['chart_item']}" if chart else ev["chart_item"]
    base = ev.get("base_fault")
    base_text = f"A {base['A']} : B {base['B']}" if base else "확정하지 못했어요"
    lines = [f"- **도표**: {chart or '확정하지 못했어요'}", f"- **기본과실**: {base_text}"]
    if ev.get("situation_summary"):
        lines.append(f"- **영상 상황**: {_one_line(ev['situation_summary'])}")
    if ev.get("quote"):
        lines.append(f"- **원문 인용**: {_one_line(ev['quote'])}")
    if ev.get("explanation"):
        lines.append(f"- **판단 근거**: {_one_line(ev['explanation'])}")
    cand = ev.get("candidate")
    if isinstance(cand, dict) and cand:
        text = str(cand.get("chart") or "후보 도표")
        miss = cand.get("missing_conditions")
        if miss:
            miss = miss if isinstance(miss, list) else [miss]
            text += " (확인 필요: " + ", ".join(_one_line(m) for m in miss) + ")"
        lines.append(f"- **후보 도표**: {text}")
    if ev.get("source"):
        lines.append(f"- **출처**: {ev['source']}")
    st.markdown("\n".join(lines))

    top1 = res["top3"][0]
    try:
        differs = base is not None and float(base["A"]) != float(top1["rate_A"])
    except (TypeError, ValueError):
        differs = False
    if differs:
        st.caption(f"근거 설명은 상황 단서로 인정기준을 찾은 결과라, 1위 유형의 기본과실(A {top1['rate_A']:g})과 다를 수 있어요.")
    st.caption("근거 설명은 LLM이 만든 문장이라 참고용으로만 봐 주세요.")


def show_footer():
    st.divider()
    st.caption(SOURCE_NOTE)


def stop():
    show_footer()
    st.stop()


# ---------------------------------------------------------------- 페이지
st.set_page_config(page_title="교통사고 과실 분석 데모", layout="centered")
st.title("교통사고 과실 분석")
st.caption("블랙박스 영상으로 사고 유형과 과실비율을 예측하고 근거를 보여 줍니다.")

health, err = api_get("/health")
if err:
    st.error(err)
    stop()

with st.sidebar:
    if health["mode"] == "model":
        st.success("모델 연결됨: 올린 영상을 직접 분석해요.")
    else:
        st.info("예시 모드: 모델 파일이 없어 예시 영상만 분석해요.")
        if health.get("load_errors"):
            with st.expander("모델을 못 불러온 이유"):
                st.json(health["load_errors"])
    if not health.get("rag_loaded"):
        st.caption("근거 설명(RAG)은 연결되지 않았어요.")
        if health.get("load_errors", {}).get("rag"):
            with st.expander("근거 설명을 못 불러온 이유"):
                st.code(health["load_errors"]["rag"])
    if not health.get("type_table"):
        st.warning("type_table.csv를 찾지 못해 유형 설명 없이 보여 줘요.")
    st.markdown("### 예시로 보기")
    samples, _ = api_get("/samples")
    picked = st.selectbox("예시 영상", ["(선택 안 함)"] + (samples["videos"] if samples else []))

# 1. 업로드
st.subheader("1. 영상 업로드")
uploaded = st.file_uploader("블랙박스 영상 (mp4, 사고 앞뒤 10초 권장)", type=["mp4", "avi", "mov"])
st.caption(PRIVACY_NOTE)

if uploaded is not None:
    key = f"upload:{uploaded.name}:{uploaded.size}"
elif picked != "(선택 안 함)":
    key = f"sample:{picked}"
else:
    st.info("영상을 업로드하거나, 왼쪽에서 예시 영상을 골라 주세요.")
    stop()

if st.session_state.get("key") != key:
    st.session_state.update(key=key, start_time=0, center_s=None, need_center=None,
                            result=None, error=None, done=False)
    st.session_state.pop("side_pick", None)

if uploaded is not None:
    with st.spinner("영상을 재생할 수 있게 준비하고 있어요..."):
        playable = to_browser_video(uploaded.getvalue())
    if playable is None:
        st.caption("이 영상은 브라우저에서 바로 재생되지 않을 수 있어요. (`pip install imageio-ffmpeg`로 변환 도구를 설치하면 해결돼요)")
        playable = uploaded.getvalue()
    st.video(playable, format="video/mp4", start_time=st.session_state["start_time"])

# 분석 요청 (영상마다 한 번)
if not st.session_state["done"]:
    with st.spinner("영상을 분석하고 있어요..."):
        if uploaded is not None:
            res, err = api_analyze(uploaded.name, uploaded.getvalue(), st.session_state["center_s"])
        else:
            res, err = api_get(f"/results/{picked}")
    st.session_state["done"] = True
    if isinstance(err, dict) and err.get("code") == "need_center":
        st.session_state["need_center"] = err
        err = None
    st.session_state["result"], st.session_state["error"] = res, err

# 12초를 넘는 영상: 사고 시점 선택
nc = st.session_state["need_center"]
if nc and st.session_state["result"] is None:
    st.warning(nc["message"])
    dur = float(nc["duration_s"])
    center = st.slider("사고 시점 (초)", 0.0, dur, dur / 2, 0.5)
    st.caption("고른 시점의 앞뒤 5초만 잘라서 분석해요.")
    if st.button("이 시점으로 분석하기"):
        st.session_state.update(center_s=center, done=False, need_center=None)
        st.rerun()
    stop()

if st.session_state["error"]:
    st.error(st.session_state["error"])
    stop()

res = st.session_state["result"]

# 2. 결과
st.subheader("2. 분석 결과")
badge = "1인칭 영상 (내 블랙박스)" if res.get("viewpoint") == 1 else "3인칭 영상"
src = "모델 분석" if res.get("source") == "model" else "예시 결과"
st.markdown(f"`{badge}` `{src}` &nbsp; {res['video_name']}", unsafe_allow_html=True)
if res.get("timing", {}).get("total_s"):
    st.caption(f"처리 시간 {res['timing']['total_s']}초")
if st.session_state["center_s"] is not None:
    st.caption(f"영상의 {st.session_state['center_s']:g}초 앞뒤 5초를 분석했어요.")

if res.get("collision_time_s") is None:
    st.error("판단 불가: 충돌 순간을 찾지 못했어요. 사고 순간이 담긴 영상을 다시 업로드해 주세요.")
    stop()

side = show_fault(res)
st.divider()
show_top3(res, side)
st.divider()
show_situation(res)
st.divider()
show_timeline(res, uploaded is not None)
show_details(res)
st.divider()
show_evidence(res)

show_footer()