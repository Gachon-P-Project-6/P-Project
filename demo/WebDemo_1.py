# -*- coding: utf-8 -*-
"""
교통사고 과실비율 분석 데모 - 화면 (Streamlit)

분석은 백엔드(demo/api_server.py)에 요청한다. 백엔드를 먼저 실행해야 한다.

흐름: 영상 + 상황 질문 입력 → 분석 → 1안(가장 가능성 높은 판단)과 2안 → 근거
      → 정보가 부족하면 되묻기 → 답만 보내 다시 판단(영상 재분석 없음)

실행 (P-Project 폴더에서, 터미널 2개)
    터미널(서버)    uvicorn demo.api_server:app --port 8000
    터미널(웹)      streamlit run demo/WebDemo_1.py
"""
import json
import os
import subprocess
import tempfile
import time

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
SIDE_TEXT = {"user": "입력한 답으로 내 차를 정했어요.", "user_pick": "직접 고른 쪽을 내 차로 정했어요.",
             "model": "영상만 보고 내 차를 추정했어요. 아래에서 답을 입력하면 더 정확해져요."}
FIRST_QUESTIONS = ("my_progress", "other_direction")   # 영상과 함께 먼저 받는 질문
SOURCE_NOTE = "이 결과물은 한국지능정보사회진흥원의 AI Hub 교통사고 영상 데이터를 활용하였습니다."
PRIVACY_NOTE = ("영상에는 번호판, 얼굴 같은 개인정보가 담길 수 있어요. 업로드 된 영상은 분석이 끝나면 "
                "바로 삭제돼요. 분석결과는 참고용이며 법적 효력이 없어요.")
OFF_MSG = "백엔드가 꺼져 있어요. P-Project 폴더에서 `uvicorn demo.api_server:app --port 8000`을 먼저 실행해 주세요."
BUSY_MSG = "서버가 다른 분석을 처리 중이거나 켜지는 중이에요. 잠시 후 새로고침(F5)하거나 다시 시도해 주세요."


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
    except requests.Timeout:
        return None, BUSY_MSG
    except requests.ConnectionError:
        return None, OFF_MSG
    return (r.json(), None) if r.status_code == 200 else (None, _detail(r))


def api_analyze(file_name: str, data: bytes, center_s=None, answers=None):
    """영상 분석 요청. 에러는 문장 또는 {"code": ...}"""
    form = {"answers": json.dumps(answers or {}, ensure_ascii=False)}
    if center_s is not None:
        form["center_s"] = str(center_s)
    try:
        r = requests.post(f"{API_URL}/analyze",
                          files={"video": (file_name, data, "video/mp4")},
                          data=form, timeout=300)
    except requests.Timeout:
        return None, BUSY_MSG
    except requests.ConnectionError:
        return None, OFF_MSG
    return (r.json(), None) if r.status_code == 200 else (None, _detail(r))


def api_answer(res: dict, answers: dict, side=None):
    """영상 재분석 없이 사용자 답으로 다시 판단"""
    body = {"analysis_id": res.get("analysis_id"), "answers": answers, "side": side, "source": res.get("source")}
    try:
        r = requests.post(f"{API_URL}/answer", json=body, timeout=120)
    except requests.Timeout:
        return None, BUSY_MSG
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


# ---------------------------------------------------------------- 입력 양식
def question_select(q: dict, key: str, current: str = ""):
    """질문 하나를 선택 상자로. 반환값은 value 코드("" = 모름)."""
    values = [o["value"] for o in q["options"]]
    labels = {o["value"]: o["label"] for o in q["options"]}
    index = values.index(current) if current in values else values.index("") if "" in values else 0
    return st.selectbox(q["text"], values, index=index, format_func=lambda v: labels[v], key=key)


def answer_form(questions: list, key: str, current: dict, first_only=False) -> dict:
    answers = {}
    first = [q for q in questions if q["id"] in FIRST_QUESTIONS]
    rest = [q for q in questions if q["id"] not in FIRST_QUESTIONS]
    for q in first:
        answers[q["id"]] = question_select(q, f"{key}_{q['id']}", current.get(q["id"], ""))
    if rest:
        with st.expander("상황 더 입력하기 (선택)", expanded=not first_only):
            for q in rest:
                answers[q["id"]] = question_select(q, f"{key}_{q['id']}", current.get(q["id"], ""))
    return {k: v for k, v in answers.items() if v}


# ---------------------------------------------------------------- 결과 화면
def show_main(res: dict):
    st.markdown("#### 가장 가능성 높은 판단")
    top1 = res["top3"][0]
    side = res.get("my_side") if res.get("viewpoint") == 1 else None
    c1, c2 = st.columns(2)
    if side:
        mine = to_my_fault(top1["rate_A"], side)
        c1.metric("내 과실", f"{mine:g}")
        c2.metric("상대 과실", f"{100 - mine:g}")
        st.caption(SIDE_TEXT.get(res.get("side_source"), ""))
    else:
        c1.metric("A차 과실", f"{top1['rate_A']:g}")
        c2.metric("B차 과실", f"{100 - top1['rate_A']:g}")
        if res.get("viewpoint") != 1:
            st.caption("3인칭 영상이라 어느 쪽이 내 차인지 정하지 않았어요.")
    prob = top1.get("prob_cal") if top1.get("prob_cal") is not None else top1.get("prob")
    st.markdown(f"**{top1['type']}번 유형** · {top1.get('desc') or '(유형 설명 없음)'}")
    st.caption(f"이 유형일 가능성 {prob:.0%}" + (" (보정한 확률)" if res.get("calibrated") else ""))

    alt = res.get("alternative")
    if res.get("low_confidence"):
        rates = [to_my_fault(c["rate_A"], side) if side else c["rate_A"] for c in res["top3"]]
        if side and res.get("my_fault_range") and res.get("side_source") != "user_pick":
            rates = res["my_fault_range"]   # 서버가 후보 유형마다 사용자 답으로 내 차 A/B를 따로 정해 계산한 범위
        who = "내 과실" if side else "A차 과실"
        st.warning(f"모델의 확신이 낮아요. 후보 유형에 따라 {who}이 {min(rates):g}~{max(rates):g} 사이일 수 있어요. "
                   "아래에서 상황을 더 입력하면 판단에 도움이 돼요.")
    elif alt:
        mine = alt.get("my_fault")
        rate = f"내 과실 {mine:g}" if (mine is not None and side) else f"A차 과실 {alt['rate_A']:g}"
        p = alt.get("prob_cal")
        st.info(f"**상황에 따라 바뀔 수 있어요** · {alt['type']}번 유형이라면 {rate}"
                + (f" (가능성 {p:.0%})" if p is not None else "")
                + f"\n\n{alt.get('desc') or ''}")


def need_more(res: dict) -> list:
    """더 물어볼 질문 id 목록 (A/B가 안 갈렸거나 근거 판단이 보류된 경우)"""
    if res.get("viewpoint") != 1 or not res.get("questions"):
        return []
    answered = set((res.get("user_answers") or {}).keys())
    ask = [q for q in ((res.get("side_check") or {}).get("ask") or []) if q not in answered]
    ev = res.get("evidence") or {}
    if ev.get("rag_status") == "insufficient_evidence" or ev.get("status") == "no_query":
        ask += [q["id"] for q in res["questions"] if q["id"] not in answered and q["id"] not in ask]
    return ask


# ---------------------------------------------------------------- 되묻기 (AI와 대화하듯, 멘토링 반영)
# 말풍선 문장은 결과 숫자로 만든 정해진 문장이다 (LLM이 만들지 않음 → 숫자를 지어내지 않음).
def _ro(n) -> str:
    """숫자 뒤 조사 '로/으로'"""
    n = int(round(float(n)))
    return "으로" if n % 10 in (0, 1, 3, 6, 7, 8) else "로"


def _fault_of(res: dict):
    side = res.get("my_side") if res.get("viewpoint") == 1 else None
    return to_my_fault(res["top3"][0]["rate_A"], side) if side else None


def result_message(res: dict, prev: dict = None) -> str:
    """결과를 사람에게 말하듯 정리한 문장"""
    top1 = res["top3"][0]
    mine = _fault_of(res)
    lines = []
    if prev is not None:
        before = _fault_of(prev)
        if before is not None and mine is not None and before != mine:
            lines.append(f"알려 주신 내용으로 다시 보니 내 과실이 **{before:g}에서 {mine:g}{_ro(mine)}** 바뀌었어요.")
        else:
            lines.append("알려 주신 내용으로 다시 판단해 봤어요.")
    if mine is not None:
        lines.append(f"지금 정보로는 **내 과실 {mine:g} : 상대 과실 {100 - mine:g}**일 가능성이 가장 높아요.")
    else:
        lines.append(f"지금 정보로는 **A차 {top1['rate_A']:g} : B차 {100 - top1['rate_A']:g}**일 가능성이 가장 높아요.")
    same_type = prev is not None and prev["top3"][0]["type"] == top1["type"]
    if top1.get("desc") and not same_type:          # 다시 판단해도 유형이 같으면 설명을 반복하지 않음
        lines.append(f"{top1['type']}번 유형({top1['desc']}) 사고와 가장 비슷해 보여요.")
    alt = res.get("alternative")
    if res.get("low_confidence"):
        rates = res.get("my_fault_range") if (mine is not None and res.get("side_source") != "user_pick") else None
        if not rates:
            rates = [to_my_fault(c["rate_A"], res.get("my_side")) if mine is not None else c["rate_A"] for c in res["top3"]]
        if min(rates) != max(rates):
            lines.append(f"다만 영상만으로는 확신이 낮아서, 상황에 따라 {min(rates):g}~{max(rates):g} 사이일 수도 있어요.")
    elif alt:
        f = alt.get("my_fault")
        what = f"내 과실 {f:g}" if (f is not None and mine is not None) else f"A차 과실 {alt['rate_A']:g}"
        lines.append(f"다만 상황에 따라 {alt['type']}번 유형으로 보면 {what}{_ro(f if f is not None else alt['rate_A'])} 바뀔 수 있어요.")
    return "\n\n".join(lines)


def _say(role: str, text: str):
    st.session_state["chat"].append({"role": role, "text": text, "new": role == "assistant"})


def _typing(text: str):
    for ch in text:
        yield ch
        time.sleep(0.012)


def _ask_next(res: dict) -> bool:
    """아직 안 물어본 부족한 질문이 있으면 하나 묻는다"""
    names = {q["id"]: q["text"] for q in res.get("questions") or []}
    todo = [q for q in need_more(res) if q not in st.session_state["asked"] and q in names]
    if not todo:
        st.session_state["pending_q"] = None
        return False
    st.session_state["pending_q"] = todo[0]
    _say("assistant", names[todo[0]])
    return True


def rejudge(res: dict, answers: dict, side=None, user_text=None):
    """답을 보내 다시 판단하고, 결과를 말풍선으로 남긴다 (영상 재분석 없음)"""
    if user_text:
        _say("user", user_text)
    with st.spinner("다시 판단하고 있어요..."):
        new, err = api_answer(res, answers, side=side)
    if err:
        _say("assistant", f"다시 판단하지 못했어요. {err}")
        return
    st.session_state["result"] = new
    st.session_state["chat_answers"] = {}
    _say("assistant", result_message(new, prev=res))
    if not _ask_next(new):
        _say("assistant", "더 알려 주실 내용이 있으면 아래 '직접 입력하기'에서 답을 바꿔 볼 수 있어요.")


def show_followup(res: dict):
    """부족한 정보를 AI가 대화하듯 하나씩 되묻고, 답만 보내 다시 판단"""
    if res.get("viewpoint") != 1 or not res.get("questions"):
        return
    st.markdown("#### AI와 상황 확인하기")
    if st.session_state.get("chat") is None:          # 이 영상의 첫 결과 → 대화 시작
        st.session_state.update(chat=[], asked=[], pending_q=None, chat_answers={})
        _say("assistant", result_message(res))
        if need_more(res):
            _say("assistant", "정확하게 판단하려면 몇 가지만 더 여쭤볼게요.")
            _ask_next(res)
        else:
            _say("assistant", "답을 바꾸고 싶으면 아래 '직접 입력하기'에서 고칠 수 있어요. 영상은 다시 분석하지 않아요.")

    for m in st.session_state["chat"]:
        with st.chat_message(m["role"]):
            if m["new"]:
                st.write_stream(_typing(m["text"]))
                m["new"] = False
            else:
                st.markdown(m["text"])

    qid = st.session_state.get("pending_q")
    q = next((x for x in res["questions"] if x["id"] == qid), None)
    if q:
        opts = [o for o in q["options"] if o["value"]] + [o for o in q["options"] if not o["value"]]  # '모름'은 맨 뒤
        cols = st.columns(len(opts))
        for col, o in zip(cols, opts):
            if col.button(o["label"], key=f"chat_{len(st.session_state['chat'])}_{qid}_{o['value']}", width="stretch"):
                _say("user", o["label"])
                st.session_state["asked"].append(qid)
                if o["value"]:
                    st.session_state["chat_answers"][qid] = o["value"]
                if not _ask_next(res):                # 물어볼 게 끝나면 모은 답으로 한 번에 다시 판단
                    new_answers = st.session_state["chat_answers"]
                    if new_answers:
                        rejudge(res, {**(res.get("user_answers") or {}), **new_answers})
                    else:
                        _say("assistant", "괜찮아요. 지금 정보로는 위 판단이 가장 가능성이 높아요.")
                st.rerun()

    current = res.get("user_answers") or {}
    with st.expander("직접 입력하기 (답을 한꺼번에 고치기)"):
        with st.form("followup"):
            answers = {}
            for x in res["questions"]:
                answers[x["id"]] = question_select(x, f"re_{x['id']}", current.get(x["id"], ""))
            if st.form_submit_button("이 정보로 다시 판단하기", type="primary"):
                rejudge(res, {k: v for k, v in answers.items() if v}, user_text="입력한 내용으로 다시 판단해 주세요.")
                st.rerun()

    options = (res.get("side_check") or {}).get("options") or []
    if len(options) == 2:
        undecided = res.get("side_source") == "model"
        with st.expander("내 차가 어느 쪽인지 직접 고르기", expanded=undecided and bool(current)):
            st.caption(f"{res['top3'][0]['type']}번 유형의 두 차 설명이에요. 내 차에 해당하는 쪽을 골라 주세요.")
            pick = st.radio("내 차는", [o["side"] for o in options], horizontal=False,
                            format_func=lambda s: next(o["text"] for o in options if o["side"] == s), key="side_pick")
            if st.button("이 차가 내 차예요"):
                text = next(o["text"] for o in options if o["side"] == pick)
                rejudge(res, current, side=pick, user_text=f"내 차는 '{text}' 쪽이에요.")
                st.rerun()


def show_top3(res: dict):
    side = res.get("my_side") if res.get("viewpoint") == 1 else None
    with st.expander("후보 유형 자세히 보기"):
        rows = []
        for rank, c in enumerate(res["top3"], start=1):
            mine = to_my_fault(c["rate_A"], side)
            p = c.get("prob_cal") if c.get("prob_cal") is not None else c["prob"]
            rows.append({
                "순위": rank,
                "유형": f"{c['type']}번",
                "설명": c.get("desc") or "(유형 설명 없음)",
                "가능성": f"{p:.1%}",
                "기본과실(A:B)": f"{c['rate_A']:g} : {100 - c['rate_A']:g}",
                "내 과실": "-" if mine is None else f"{mine:g}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("같은 영상이라도 신호, 진입 순서 같은 상황에 따라 유형이 달라질 수 있어요.")


def show_situation(res: dict):
    st.markdown("#### 판단 단서")
    if res.get("viewpoint") != 1:
        st.info("3인칭 영상이라 신호·진입 순서 같은 상황 단서를 뽑지 않았어요.")
        return
    found = {s["attr"]: s for s in res.get("situation", []) if s.get("value") != "unknown"}
    labels = dict(SITUATION_LABELS, my_road="길 넓이")
    for attr, label in labels.items():
        s = found.get(attr)
        if s and s.get("source") == "user":
            st.markdown(f"- **{label}**: {s['text']}  `내 입력`")
        elif s:
            st.markdown(f"- **{label}**: {s['text']}  `영상 {s['prob']:.0%}`")
        elif attr != "my_road":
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
    side = res.get("my_side") if res.get("viewpoint") == 1 else None
    if base and side in ("A", "B"):   # base는 데이터셋 A/B 순서라 PDF 원문의 A/B와 다를 수 있음 → 내 차/상대 차로 표시
        other = "B" if side == "A" else "A"
        base_text = f"내 차 {base[side]} : 상대 차 {base[other]}"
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
st.caption("블랙박스 영상과 간단한 상황 정보로 사고 유형과 과실비율을 예측하고 근거를 보여 줍니다.")

health, err = api_get("/health")
if err:
    st.error(err)
    stop()

with st.sidebar:
    if health["mode"] == "model":
        st.success("모델 연결됨: 업로드한 영상을 직접 분석해요.")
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

qdata, _ = api_get("/questions")
QUESTIONS = (qdata or {}).get("questions") or []

# 1. 영상과 상황 입력
st.subheader("1. 영상과 사고 상황 입력")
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
                            result=None, error=None, answers={}, chat=None)
    st.session_state.pop("side_pick", None)

if uploaded is not None:
    with st.spinner("영상을 재생할 수 있게 준비하고 있어요..."):
        playable = to_browser_video(uploaded.getvalue())
    if playable is None:
        st.caption("이 영상은 브라우저에서 바로 재생되지 않을 수 있어요. (`pip install imageio-ffmpeg`로 변환 도구를 설치하면 해결돼요)")
        playable = uploaded.getvalue()
    st.video(playable, format="video/mp4", start_time=st.session_state["start_time"])

if st.session_state["result"] is None and not st.session_state["need_center"]:
    with st.form("first_input"):
        if QUESTIONS:
            st.markdown("**사고 상황을 알려 주세요** · 모르면 '모름'으로 두셔도 돼요.")
            answers = answer_form(QUESTIONS, "q", st.session_state["answers"], first_only=True)
        else:
            answers = {}
        go = st.form_submit_button("분석하기", type="primary")
    if not go:
        stop()
    st.session_state["answers"] = answers
    with st.spinner("영상을 분석하고 있어요... (1분 정도 걸려요. 다른 분석이 진행 중이면 더 걸릴 수 있어요.)"):
        if uploaded is not None:
            res, err = api_analyze(uploaded.name, uploaded.getvalue(), st.session_state["center_s"], answers)
        else:
            res, err = api_get(f"/results/{picked}")
            if res and answers:
                res, err = api_answer(res, answers)
    if isinstance(err, dict) and err.get("code") == "need_center":
        st.session_state["need_center"] = err
        st.rerun()
    st.session_state["result"], st.session_state["error"] = res, err

# 12초를 넘는 영상: 사고 시점 선택
nc = st.session_state["need_center"]
if nc and st.session_state["result"] is None:
    st.warning(nc["message"])
    dur = float(nc["duration_s"])
    center = st.slider("사고 시점 (초)", 0.0, dur, dur / 2, 0.5)
    st.caption("고른 시점의 앞뒤 5초만 잘라서 분석해요.")
    if st.button("이 시점으로 분석하기", type="primary"):
        with st.spinner("영상을 분석하고 있어요... (1분 정도 걸려요. 다른 분석이 진행 중이면 더 걸릴 수 있어요)"):
            res, err = api_analyze(uploaded.name, uploaded.getvalue(), center, st.session_state["answers"])
        st.session_state.update(center_s=center, need_center=None, result=res, error=err)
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
    st.error("분석 불가: 영상에서 충돌 순간을 찾지 못했어요. 사고 순간이 담긴 영상을 다시 업로드해 주세요.")
    stop()
vc = res.get("video_check") or {}
if not vc.get("ok", True):
    st.warning("영상 확인 필요: " + vc["reason"])

show_main(res)
st.divider()
show_evidence(res)
st.divider()
show_followup(res)
st.divider()
show_situation(res)
show_top3(res)
st.divider()
show_timeline(res, uploaded is not None)
show_details(res)

show_footer()
