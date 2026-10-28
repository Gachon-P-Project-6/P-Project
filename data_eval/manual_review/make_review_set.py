"""
M1 데이터·평가 - 수작업 정답 시트 만들기 (make_review_set.py)

계획서 6.1: '신호·진입 순서의 정답은 유형 설명문에서 자동으로 만들고, 일부(개발 60건, 테스트 100건)는
팀원 2명이 따로 표시해 일치도를 확인한다.'

뽑는 방법 (1인칭 영상만, 시드 고정):
  - 진입 순서 정답이 있는 영상은 전부 넣는다 (개발 29, 테스트 54건으로 수가 적기 때문)
  - 나머지는 신호 정답이 있는 영상에서 신호 색 비율대로 채운다
  - 순서는 섞는다 (같은 유형이 몰려 있지 않게)

결과 (manual_review 폴더):
  평가자1.xlsx, 평가자2.xlsx   두 사람이 각자 채우는 시트 (자동 정답은 들어 있지 않음)
  review_list.csv              번호 - 영상 이름 목록 (export_review_videos.py 입력)
  answer_key.csv               자동 정답 (평가자에게 보여 주지 않는다)

사용법 (m1_데이터평가 폴더에서):
    python manual_review/make_review_set.py
"""
import argparse, collections, csv, os, random

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

SIGNAL_CHOICES = ["녹색", "녹색 좌회전", "황색", "적색", "신호등 없음", "안 보임"]
ENTRY_CHOICES = ["내가 먼저", "상대가 먼저", "판단 불가"]
FONT = "맑은 고딕"


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def pick(rows, n, rng):
    """진입 순서 정답 있는 영상 전부 + 신호 정답 있는 영상을 색 비율대로"""
    entry = [r for r in rows if r["first_entry_me"]]
    sig = [r for r in rows if r["my_signal_entry"] and not r["first_entry_me"]]
    chosen = list(entry)
    k = max(0, n - len(chosen))
    by = collections.defaultdict(list)
    for r in sig:
        by[r["my_signal_entry"]].append(r)
    quota = {c: int(k * len(v) / len(sig)) for c, v in by.items()}
    for c in sorted(by, key=lambda c: -(k * len(by[c]) / len(sig) - quota[c]))[: k - sum(quota.values())]:
        quota[c] += 1
    for c, v in sorted(by.items()):
        v = sorted(v, key=lambda r: r["video_name"])
        chosen += rng.sample(v, min(quota[c], len(v)))
    rng.shuffle(chosen)
    return chosen


def make_sheet(path, items, who):
    wb = Workbook()
    thin = Side(style="thin", color="BFBFBF")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    head_fill = PatternFill("solid", start_color="1F3864")
    input_fill = PatternFill("solid", start_color="FFF2CC")

    # 안내 시트
    g = wb.active
    g.title = "안내"
    guide = [
        f"수작업 정답 표시 시트 ({who})",
        "",
        "목적: 사고 유형 설명에서 자동으로 만든 '신호 색·진입 순서' 정답이 실제 영상과 맞는지 확인합니다.",
        "다른 평가자와 상의하지 말고 각자 표시합니다. (두 사람의 일치도를 계산합니다)",
        "",
        "하는 법",
        "1. '표시' 시트의 번호 순서대로 review_videos 폴더의 영상을 엽니다 (파일 이름 앞 번호 = 시트 번호).",
        "2. 모든 영상은 블랙박스 1인칭 영상입니다. '내 차' = 영상을 찍은 차입니다.",
        "3. 노란 칸 두 개를 목록에서 고릅니다. 직접 입력하지 말고 목록에서 고르세요.",
        "",
        "내 차 신호 (교차로에 들어갈 때 내 차 앞 신호등 색)",
        "   녹색 / 녹색 좌회전 / 황색 / 적색 : 보이는 색",
        "   신호등 없음 : 교차로에 신호등이 없음",
        "   안 보임 : 신호등이 있지만 화면에서 색을 확인할 수 없음",
        "진입 순서 (두 차 중 교차로에 먼저 들어간 차)",
        "   내가 먼저 / 상대가 먼저 / 판단 불가 (영상으로 알 수 없음)",
        "",
        "예시 (실제 표시 시트에는 쓰지 않음)",
    ]
    for i, t in enumerate(guide, 1):
        g.cell(row=i, column=1, value=t).font = Font(name=FONT, size=11, bold=(i in (1, 6, 11, 15, 18)))
    ex_row = len(guide) + 1
    for j, h in enumerate(["번호", "세트", "영상 파일", "내 차 신호", "진입 순서", "메모"], 1):
        c = g.cell(row=ex_row, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = head_fill
    for j, v in enumerate(["예", "dev", "000_bb_1_..._000.mp4", "적색", "판단 불가", "신호가 바뀌는 순간 진입"], 1):
        g.cell(row=ex_row + 1, column=j, value=v).font = Font(name=FONT, italic=True, color="7F7F7F")
    g.column_dimensions["A"].width = 14
    for col in "BCDEF":
        g.column_dimensions[col].width = 18

    # 표시 시트
    ws = wb.create_sheet("표시")
    headers = ["번호", "세트", "영상 파일", "내 차 신호", "진입 순서", "메모"]
    for j, h in enumerate(headers, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = head_fill
        c.alignment = Alignment(horizontal="center")
        c.border = border
    for i, it in enumerate(items, 2):
        vals = [it["no"], it["split"], it["file"], None, None, None]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=10)
            c.border = border
            if j in (4, 5, 6):
                c.fill = input_fill
    last = len(items) + 1
    dv1 = DataValidation(type="list", formula1='"' + ",".join(SIGNAL_CHOICES) + '"', allow_blank=True,
                         showErrorMessage=True, errorTitle="목록에서 고르세요", error="목록에 있는 값만 넣을 수 있습니다.")
    dv2 = DataValidation(type="list", formula1='"' + ",".join(ENTRY_CHOICES) + '"', allow_blank=True,
                         showErrorMessage=True, errorTitle="목록에서 고르세요", error="목록에 있는 값만 넣을 수 있습니다.")
    ws.add_data_validation(dv1)
    ws.add_data_validation(dv2)
    dv1.add(f"D2:D{last}")
    dv2.add(f"E2:E{last}")
    ws.freeze_panes = "A2"
    for col, w in zip("ABCDEF", [7, 7, 44, 14, 14, 30]):
        ws.column_dimensions[col].width = w
    wb.active = 1
    wb.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", default=os.path.join(ROOT, "situation_labels.csv"))
    ap.add_argument("--n-dev", type=int, default=60)
    ap.add_argument("--n-test", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    gt = [r for r in read_csv(args.gt) if r["pov"] == "1"]
    chosen = []
    for split, n in (("dev", args.n_dev), ("test", args.n_test)):
        chosen += [(split, r) for r in pick([r for r in gt if r["split"] == split], n, rng)]

    items, key = [], []
    for no, (split, r) in enumerate(chosen, 1):
        f = f"{no:03d}_{r['video_name']}.mp4"
        items.append({"no": no, "split": split, "file": f})
        key.append({"no": no, "split": split, "video_name": r["video_name"], "type": r["type"],
                    "auto_my_signal": r["my_signal_entry"], "auto_first_entry": r["first_entry_me"]})

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "review_list.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["no", "split", "video_name", "file"])
        for it, k in zip(items, key):
            w.writerow([it["no"], it["split"], k["video_name"], it["file"]])
    with open(os.path.join(args.out, "answer_key.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(key[0].keys()))
        w.writeheader()
        w.writerows(key)
    for who in ("평가자1", "평가자2"):
        make_sheet(os.path.join(args.out, f"{who}.xlsx"), items, who)

    for split in ("dev", "test"):
        ks = [k for k in key if k["split"] == split]
        print(f"{split}: {len(ks)}건 | 진입 순서 정답 {sum(1 for k in ks if k['auto_first_entry'])}건 | "
              f"신호 정답 {dict(collections.Counter(k['auto_my_signal'] for k in ks if k['auto_my_signal']))}")
    print(f"저장: {args.out}  (평가자1.xlsx, 평가자2.xlsx, review_list.csv, answer_key.csv)")


if __name__ == "__main__":
    main()
