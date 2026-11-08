"""
M1 데이터·평가 - 데이터 통계 그림 (make_figures.py)

멘토링 자료와 최종보고서(과제 수행 내용)에 넣을 그림을 만든다.
  fig1_split.png       교차로 종류별 학습/개발/테스트 영상 수
  fig2_type_tail.png   사고 유형별 학습 영상 수 (희소 유형이 많은 긴 꼬리 분포)
  fig3_rate.png        과실비율(A) 분포
  fig4_traits.png      세트별 영상 특성 비율 (1인칭, 야간, 저해상도, 헷갈리는 유형, 희소 유형)
  summary.md           그림에 쓰인 숫자와 그림 설명 (보고서에 붙여 넣기용)

색: 학습=파랑, 개발=주황, 테스트=청록 (모든 그림에서 같은 색). 색약 검사 통과 팔레트.

필요한 것: pip install matplotlib
사용법 (m1_데이터평가 폴더에서):
    python make_figures.py
"""
import collections, csv, os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")

SURFACE, TEXT, TEXT2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
SPLIT_COLOR = {"train": "#2a78d6", "dev": "#eb6834", "test": "#1baf7a"}
SPLIT_NAME = {"train": "학습", "dev": "개발", "test": "테스트"}
PLACE_NAME = {"사거리교차로(신호등있음)": "사거리 (신호등 있음)", "사거리교차로(신호등없음)": "사거리 (신호등 없음)",
              "T자형교차로": "T자형 교차로", "회전교차로": "회전교차로"}


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def setup_font():
    have = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Malgun Gothic", "NanumGothic", "Noto Sans CJK KR", "AppleGothic"):
        if name in have:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams.update({
        "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "text.color": TEXT, "axes.titlesize": 13, "axes.titleweight": "bold", "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200,
    })


def style(ax, grid_axis="x"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(length=0)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("저장:", path)


def main():
    setup_font()
    labels = {r["video_name"]: r for r in read_csv(os.path.join(HERE, "labels.csv"))}
    split_of = {}
    for s in ("train", "dev", "test"):
        for r in read_csv(os.path.join(HERE, "splits", "v2", f"{s}.csv")):
            split_of[r["video_name"]] = s
    rows = [dict(labels[n], split=s) for n, s in split_of.items()]
    by = {s: [r for r in rows if r["split"] == s] for s in ("train", "dev", "test")}
    train_cnt = collections.Counter(int(r["type"]) for r in by["train"])
    md = ["# 데이터 통계 그림", "", "`python make_figures.py`로 다시 만들 수 있다. 분할은 splits/v2 기준 (중복 정리).", ""]

    # ---------------- fig1: 교차로 종류별 분할
    places = list(PLACE_NAME)
    fig, ax = plt.subplots(figsize=(8, 4))
    h = 0.26
    for k, s in enumerate(("train", "dev", "test")):
        vals = [sum(1 for r in by[s] if r["place_name"] == p) for p in places]
        ys = [i + (k - 1) * h for i in range(len(places))]
        ax.barh(ys, vals, height=h * 0.9, color=SPLIT_COLOR[s], label=f"{SPLIT_NAME[s]} ({len(by[s]):,}건)")
        for y, v in zip(ys, vals):
            ax.text(v + 15, y, f"{v:,}", va="center", fontsize=8.5, color=TEXT2)
    ax.set_yticks(range(len(places)))
    ax.set_yticklabels([PLACE_NAME[p] for p in places])
    ax.invert_yaxis()
    ax.set_xlabel("영상 수")
    ax.set_title("교차로 종류별 데이터 분할", loc="left")
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    save(fig, "fig1_split.png")
    md += ["## 그림 1. 교차로 종류별 데이터 분할", "",
           "| 교차로 | 학습 | 개발 | 테스트 |", "|---|---|---|---|"]
    for p in places:
        md.append(f"| {PLACE_NAME[p]} | " + " | ".join(f"{sum(1 for r in by[s] if r['place_name'] == p):,}"
                                                     for s in ('train', 'dev', 'test')) + " |")
    md.append(f"| 합계 | {len(by['train']):,} | {len(by['dev']):,} | {len(by['test']):,} |")
    md += ["", "AI Hub 검증 세트 645건을 테스트로 고정하고, AI Hub 학습 세트에서 라벨 불일치 19건을 뺀 뒤 "
           "사고 유형 비율을 유지하며 개발 세트 450건을 떼어 냈다. 교차로 종류의 비율은 세 세트가 비슷하다.", ""]

    # ---------------- fig2: 유형별 학습 영상 수 (긴 꼬리)
    counts = sorted(train_cnt.values(), reverse=True)
    rare_types = sum(1 for c in counts if c < 30)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(range(len(counts)), counts, width=0.8, color=SPLIT_COLOR["train"])
    ax.axhline(30, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(len(counts) - 1, 34, "희소 기준 30건", ha="right", fontsize=9, color=TEXT2)
    top = counts[0]
    ax.annotate(f"최다 {top}건", xy=(0, top), xytext=(6, top * 0.92), fontsize=9, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
    ax.set_xlim(-1, len(counts))
    ax.set_xticks([0, 24, 49, 74, len(counts) - 1])
    ax.set_xticklabels(["1", "25", "50", "75", str(len(counts))])
    ax.set_xlabel(f"사고 유형 (학습 영상 수가 많은 순, 총 {len(counts)}개)")
    ax.set_ylabel("학습 영상 수")
    ax.set_title(f"사고 유형별 학습 영상 수: {len(counts)}개 중 {rare_types}개가 30건 미만", loc="left")
    style(ax, "y")
    save(fig, "fig2_type_tail.png")
    rare_test = sum(1 for r in by["test"] if train_cnt[int(r["type"])] < 30)
    top10 = sum(counts[:10]) / sum(counts)
    md += ["## 그림 2. 사고 유형별 학습 영상 수", "",
           f"- 학습 세트의 사고 유형 {len(counts)}개 중 **{rare_types}개가 학습 영상 30건 미만**인 희소 유형이다.",
           f"- 가장 많은 10개 유형이 학습 영상의 {100 * top10:.1f}%를 차지한다. 최다 {counts[0]}건, 최소 {counts[-1]}건.",
           f"- 테스트 645건 중 희소 유형 영상은 {rare_test}건({100 * rare_test / len(by['test']):.1f}%)이다. "
           "(계획서의 88건·13.6%는 중복 정리 전 AI Hub 학습 세트 전체로 센 값이다. v2는 중복 사본을 빼서 학습 영상이 줄었기 때문에 30건 미만 유형이 늘었다.)", ""]

    # ---------------- fig3: 과실비율 분포
    allrows = by["train"] + by["dev"] + by["test"]
    rc = collections.Counter(int(r["rate_A"]) for r in allrows)
    xs = sorted(rc)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.bar(range(len(xs)), [rc[x] for x in xs], width=0.75, color=SPLIT_COLOR["train"])
    for i, x in enumerate(xs):
        ax.text(i, rc[x] + 15, f"{rc[x]:,}", ha="center", fontsize=8, color=TEXT2)
    ax.set_ylim(0, max(rc.values()) * 1.1)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(x) for x in xs], fontsize=9)
    ax.set_xlabel("과실비율 A (%)")
    ax.set_ylabel("영상 수")
    ax.set_title("과실비율 A의 분포: 10% 단위가 대부분이고 5% 단위 값이 일부 있다", loc="left")
    style(ax, "y")
    save(fig, "fig3_rate.png")
    five = sum(v for k, v in rc.items() if k % 10)
    md += ["## 그림 3. 과실비율 A 분포", "",
           f"- 영상 {len(allrows):,}건의 과실비율 A 값은 {len(xs)}종류다. 가장 많은 값은 "
           + ", ".join(f"{k}%({v:,}건)" for k, v in rc.most_common(3)) + ".",
           f"- 5% 단위 값(35, 45 등)은 {five}건({100 * five / len(allrows):.1f}%)이다. 과실비율은 사고 유형의 기본과실로 거의 결정된다(99.6%).", ""]

    # ---------------- fig4: 세트별 영상 특성
    vi = {}
    p = os.path.join(HERE, "frames", "video_info.csv")
    if os.path.exists(p):
        vi = {r["video_name"]: r for r in read_csv(p)}
    night = None
    p = os.path.join(HERE, "frames", "brightness.csv")
    if os.path.exists(p):
        night = {r["video_name"] for r in read_csv(p) if r["is_night"] == "1"}
    conf = set()
    p = os.path.join(HERE, "confusable_groups.csv")
    if os.path.exists(p):
        conf = {int(r["type"]) for r in read_csv(p)}
    traits = [("1인칭 영상", lambda r: r["pov"] == "1")]
    if night is not None:
        traits.append(("야간 (밝기 자동 분류)", lambda r: r["video_name"] in night))
    if vi:
        traits.append(("저해상도 (세로 720px 미만)", lambda r: vi.get(r["video_name"], {}).get("height", "9999") != ""
                       and int(vi[r["video_name"]]["height"]) < 720))
    if conf:
        traits.append(("헷갈리는 유형", lambda r: int(r["type"]) in conf))
    traits.append(("희소 유형 (학습 30건 미만)", lambda r: train_cnt[int(r["type"])] < 30))
    fig, ax = plt.subplots(figsize=(8, 0.75 * len(traits) + 1.2))
    h = 0.26
    table = []
    for k, s in enumerate(("train", "dev", "test")):
        vals = [100 * sum(1 for r in by[s] if f(r)) / len(by[s]) for _, f in traits]
        table.append(vals)
        ys = [i + (k - 1) * h for i in range(len(traits))]
        ax.barh(ys, vals, height=h * 0.9, color=SPLIT_COLOR[s], label=SPLIT_NAME[s])
        for y, v in zip(ys, vals):
            ax.text(v + 0.8, y, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT2)
    ax.set_yticks(range(len(traits)))
    ax.set_yticklabels([t for t, _ in traits])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("세트 안 비율 (%)")
    ax.set_title("세트별 영상 특성 비율", loc="left")
    ax.legend(frameon=False, loc="lower right")
    style(ax)
    save(fig, "fig4_traits.png")
    md += ["## 그림 4. 세트별 영상 특성 비율", "", "| 특성 | 학습 | 개발 | 테스트 |", "|---|---|---|---|"]
    for i, (t, _) in enumerate(traits):
        md.append(f"| {t} | " + " | ".join(f"{table[k][i]:.1f}%" for k in range(3)) + " |")
    md += ["", "- 1인칭 비율은 세 세트 모두 약 85%로 비슷하다. 학습 데이터와 평가 데이터의 성격이 크게 다르지 않다.",
           "- 야간은 프레임 밝기로 자동 분류한 값이며, 전체 오류는 약 2%로 추정한다(README 참고).",
           "- 헷갈리는 유형은 신호 색·진입 순서만 다른 유형 묶음(13개 묶음, 38개 유형)에 속하는 영상이다. "
           "테스트 기준 38.1%로 계획서(37%)와 거의 같다.", ""]

    with open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print("저장:", os.path.join(OUT, "summary.md"))


if __name__ == "__main__":
    main()
