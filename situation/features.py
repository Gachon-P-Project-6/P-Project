"""
M3 상황 추출 - 규칙 특징 (features.py)

det.jsonl(탐지·추적)과 flow.jsonl(배경 광류)로 영상마다 특징 약 40개를 만든다.
    (e) 충돌 시각 t_c   가장 큰 차량 박스 면적 + 광류 급변이 가장 큰 프레임
    상대 트랙            영상의 차량·이륜차·자전거 트랙 중 하나를 LightGBM으로 고름 (t_c와의 시간 거리, 영상 안 크기 순위 등).
                         정답은 프레임 라벨의 상대 차 박스(party.py)와 IoU가 가장 큰 트랙.
                         학습 영상은 이름 묶음 5겹 교차 예측, 개발·테스트는 학습 전체 모델로 고른다.
    (a) 신호등           색별 투표(면적 × 점수)를 전체, 충돌 전 3초, 충돌 전 1초, 내 차 진입 전후 구간에서
    (b) 내 차 진입 시각   횡단보도 박스가 화면 하단으로 사라진 시각
    (c) 상대 트랙         첫 출현·화면 중앙 진입 시각, 첫 x 위치, 가로 속도(광류 보정 포함), 면적 증가율, 곡률
    (d) 내 차 움직임      광류 가로 성분 누적(회전량), 속도
시간 특징은 모두 t_c 기준 상대 시각(초)이다. 없는 값은 빈칸(NaN).

사용법 (P-Project 폴더에서, detect.py, flow.py, party.py를 돌린 뒤):
    python situation/features.py
결과:
    situation/features.csv   영상 1개당 1행 (AI Hub 영상에서 나온 값이라 GitHub에 올리지 않음)
"""
import argparse, collections, csv, json, math, os, sys

import numpy as np

import common as C

MOVERS = {"vehicle": 0, "two-wheeled-vehicle": 1, "bike": 2}
LIGHTS = {"traffic-light-green": "green", "traffic-light-red": "red", "traffic-light-etc": "etc"}
MIN_SCORE = 0.25
FLOW_W = 160   # flow.py 화면 폭


def load_jsonl(paths):
    out = {}
    for p in paths:
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    out[r["video_name"]] = r
    return out


def nan_if_none(x):
    return float("nan") if x is None else x


class VideoDet:
    """det.jsonl 한 줄을 정규화 좌표(0~1)로 정리"""

    def __init__(self, rec, flow):
        self.W, self.H, self.fps = rec["width"], rec["height"], rec["src_fps"]
        self.step = rec.get("step", 3)
        self.frames = []
        for fr in rec["frames"]:
            bs = []
            for b in fr["boxes"]:
                if b["score"] < MIN_SCORE:
                    continue
                x1, y1, x2, y2 = b["xyxy"]
                bs.append({"cls": b["cls"], "score": b["score"], "tid": b["track_id"],
                           "box": (x1 / self.W, y1 / self.H, x2 / self.W, y2 / self.H),
                           "area": (x2 - x1) * (y2 - y1) / (self.W * self.H)})
            self.frames.append((fr["idx"], fr["t"], bs))
        self.t = np.array([t for _, t, _ in self.frames])
        fl = {r[0]: r[1:] for r in (flow or {}).get("flow", [])}
        # 프레임마다 광류 (그 프레임과 앞 프레임 사이). 첫 프레임은 0
        self.flow = np.array([fl.get(i, [0.0, 0.0, 0.0, 0.0]) for i, _, _ in self.frames], dtype=float)
        self.has_flow = bool(fl)

    def tracks(self, merge=True):
        tr = collections.defaultdict(list)
        for k, (i, t, bs) in enumerate(self.frames):
            for b in bs:
                if b["cls"] in MOVERS and b["tid"] >= 0:
                    tr[b["tid"]].append((k, i, t, b))
        if merge:
            tr = merge_fragments(tr)
        return tr


MERGE_GAP = 5     # 프레임 (5fps 기준 1초)
MERGE_IOU = 0.3   # 앞 조각 예상 위치와 뒤 조각 첫 박스의 최소 IoU


def merge_fragments(tr):
    """(11/9 추가) 추적이 끊겨 같은 차가 여러 ID로 나뉜 조각을 잇는다.
    앞 조각이 끝나고 MERGE_GAP 프레임 안에 시작한 뒤 조각이, 앞 조각의 마지막 박스를 속도대로 옮긴 자리와
    IoU 0.3 이상 겹치고 크기가 0.5~2배이면 같은 차로 본다. 이은 조각의 박스는 tid를 앞 조각 id로 바꾼다.
    상대 차가 두 조각 이상으로 나뉜 1인칭 영상이 37%였다."""
    segs = sorted(tr.items(), key=lambda x: x[1][0][0])
    root, has_next = {}, set()
    for tid, obs in segs:
        k0, b0 = obs[0][0], obs[0][3]
        best, best_iou = None, MERGE_IOU
        for aid, aobs in segs:
            ka = aobs[-1][0]
            if aid == tid or aid in has_next or not (0 < k0 - ka <= MERGE_GAP) or aobs[0][3]["cls"] != b0["cls"]:
                continue
            last = aobs[-1][3]["box"]
            if len(aobs) >= 2:
                prev = aobs[-2][3]["box"]
                step = max(1, aobs[-1][0] - aobs[-2][0])
                d = [(l - p) / step * (k0 - ka) for l, p in zip(last, prev)]
                last = tuple(l + x for l, x in zip(last, d))
            r = b0["area"] / (aobs[-1][3]["area"] + 1e-9)
            u = C.iou(last, b0["box"])
            if 0.5 <= r <= 2 and u > best_iou:
                best, best_iou = aid, u
        if best is not None:
            has_next.add(best)
            root[tid] = root.get(best, best)
    out = collections.defaultdict(list)
    for tid, obs in segs:
        rid = root.get(tid, tid)
        for o in obs:
            o[3]["tid"] = rid
            o[3].setdefault("tid0", tid)
        out[rid].extend(obs)
    for rid in out:
        out[rid].sort(key=lambda o: o[0])
    return out


def collision_time(v):
    """가장 큰 이동체 박스 면적과 광류 급변을 합친 점수가 가장 큰 프레임"""
    area = np.array([max([b["area"] for b in bs if b["cls"] in MOVERS and b["area"] < 0.7] or [0.0])
                     for _, _, bs in v.frames])
    mag, dy = v.flow[:, 2], v.flow[:, 1]
    jerk = np.abs(np.diff(mag, prepend=mag[:1])) + np.abs(dy)
    s = area / (area.max() or 1) + 0.5 * jerk / (jerk.max() or 1)
    k = int(np.argmax(s))
    return k, float(s[k]), float(area.max()), float(jerk.max())


REPORT_WIN = 0.75   # 초. 출력용 충돌 시각은 클립 중앙 ±0.75초 안에서 찾는다


def collision_report(v):
    """(12/1 추가) 출력용 충돌 시각: 클립 중앙 ±REPORT_WIN초 안에서 광류 크기가 가장 급하게 변한 프레임.
    AI Hub 클립은 사고 시점 앞뒤 5초로 잘려 있고(데모도 사고 시점 앞뒤 5초를 자름), 사람이 표시한 충돌 시각
    (개발 56건)과 비교하면 collision_time()의 시각은 클립 중앙보다 못했다 (±0.5초 44.6% 대 51.8%).
    신호 후보·범위 36개를 leave-one-out으로 고르면 다섯 겹 모두 이 설정이 골라졌고 ±0.5초 58.9%였다 (README 충돌 시점 절).
    collision_time()의 시각은 다른 특징의 기준점으로 그대로 쓴다 (바꾸면 검증한 속성 모델이 달라짐).
    광류가 없으면 클립 중앙."""
    center = (v.t[-1] + v.step / v.fps) / 2
    m = np.abs(v.t - center) <= REPORT_WIN
    if not v.has_flow or not m.any():
        k = int(np.argmin(np.abs(v.t - center)))
    else:
        mag = v.flow[:, 2]
        dmag = np.abs(np.diff(mag, prepend=mag[:1]))
        idx = np.nonzero(m)[0]
        k = int(idx[np.argmax(dmag[idx])])
    return k


def cand_features(v, tr, kc):
    """영상 전체의 이동체 트랙(2프레임 이상) → (트랙 id, 특징 dict)
    처음에는 t_c ±1초 트랙만 후보로 뒀는데, 정답 트랙의 20%가 그 밖에 있었다(충돌 시각 추정 오차, 중앙값 2.8초).
    그래서 영상 전체를 후보로 두고 t_c와의 시간 거리, 영상 안 상대 크기·순위를 특징으로 준다."""
    tc = v.t[kc]
    out = []
    for tid, obs in tr.items():
        if len(obs) < 2:
            continue
        ts = np.array([o[2] for o in obs])
        ar = np.array([o[3]["area"] for o in obs])
        near = [o for o in obs if abs(o[2] - tc) <= 1.0]
        kp = int(np.argmax(ar))
        bp = obs[kp][3]["box"]
        out.append((tid, {"c_dt_near": float(np.min(np.abs(ts - tc))), "c_area_peak": float(ar.max()),
                          "c_t_peak": float(ts[kp] - tc), "c_area_near": max([o[3]["area"] for o in near] or [0.0]),
                          "c_frac_near": len(near) / len(obs), "c_len": len(obs),
                          "c_dt_first": float(ts[0] - tc), "c_dt_last": float(ts[-1] - tc),
                          "c_growth": math.log((ar.max() + 1e-6) / (ar[0] + 1e-6)),
                          "c_score": float(np.mean([o[3]["score"] for o in obs])), "c_cls": MOVERS[obs[0][3]["cls"]],
                          "c_y2_peak": bp[3], "c_cx_peak": (bp[0] + bp[2]) / 2,
                          "c_dist_peak": math.hypot((bp[0] + bp[2]) / 2 - 0.5, 1 - bp[3]),
                          "c_x_first": (obs[0][3]["box"][0] + obs[0][3]["box"][2]) / 2}))
    if out:   # 영상 안 상대값
        amax = max(f["c_area_peak"] for _, f in out)
        anear = max(f["c_area_near"] for _, f in out) or 1.0
        for r, i in enumerate(sorted(range(len(out)), key=lambda i: -out[i][1]["c_area_peak"])):
            f = out[i][1]
            f.update({"c_rank_peak": r, "c_rel_peak": f["c_area_peak"] / amax,
                      "c_rel_near": f["c_area_near"] / anear, "c_n_cands": len(out)})
    return out


def label_boxes(party):
    """party.py 한 줄 → {mp4 프레임 번호: [상대 차 라벨 박스(정규화)]}"""
    if not party or not party.get("other_boxes"):
        return {}
    lw, lh = party["label_wh"]
    return {int(s) + C.LABEL_OFFSET: [(x1 / lw, y1 / lh, x2 / lw, y2 / lh) for x1, y1, x2, y2 in bs]
            for s, bs in party["other_boxes"].items()}


def track_label_iou(obs, gt):
    """트랙이 라벨 프레임에서 상대 차 박스와 겹친 평균 IoU (라벨 프레임에 안 보이면 0)"""
    ious = [max(C.iou(o[3]["box"], g) for g in gt[o[1]]) for o in obs if o[1] in gt]
    return sum(ious) / len(ious) if ious else 0.0


def match_truth(v, tr, party):
    """상대 차 라벨 박스와 IoU가 가장 큰 트랙 (평균 IoU)"""
    gt = label_boxes(party)
    best, best_iou = None, 0.0
    for tid, obs in tr.items():
        m = track_label_iou(obs, gt)
        if m > best_iou:
            best, best_iou = tid, m
    return best, best_iou


def window(v, t0, t1):
    return [k for k in range(len(v.frames)) if t0 <= v.t[k] <= t1]


def light_votes(v, ks):
    vote = collections.Counter()
    n = 0
    for k in ks:
        bs = [b for b in v.frames[k][2] if b["cls"] in LIGHTS]
        n += bool(bs)
        for b in bs:
            vote[LIGHTS[b["cls"]]] += b["area"] * b["score"]
    tot = sum(vote.values())
    return {c: (vote[c] / tot if tot else float("nan")) for c in ("green", "red", "etc")}, n


def ego_entry_time(v):
    """횡단보도 박스가 화면 하단 근처(y2 ≥ 0.85)에 마지막으로 보인 시각. 없으면 횡단보도가 마지막으로 보인 시각"""
    low, last = None, None
    for k, (_, t, bs) in enumerate(v.frames):
        cw = [b for b in bs if b["cls"] == "crosswalk"]
        if cw:
            last = t
            if max(b["box"][3] for b in cw) >= 0.85:
                low = t
    return low if low is not None else last


def track_features(v, obs, tc):
    t = np.array([o[2] for o in obs])
    cx = np.array([(o[3]["box"][0] + o[3]["box"][2]) / 2 for o in obs])
    area = np.array([o[3]["area"] for o in obs])
    ks = [o[0] for o in obs]
    # 광류 보정: 내 차가 돌면 화면 전체가 가로로 흐르므로 그만큼 뺀다 (160px 폭 기준 → 0~1)
    cum = np.cumsum(v.flow[:, 0]) / FLOW_W
    cx_comp = cx - cum[ks]
    center = [o[2] for o, x in zip(obs, cx) if abs(x - 0.5) < 0.15]
    pre = t <= tc
    def slope(x, y):
        return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 and np.ptp(x) > 0 else float("nan")
    late = (t >= tc - 1.5) & pre
    curv = float(np.mean(np.abs(np.diff(cx, 2)))) if len(cx) >= 3 else float("nan")
    return {"cp_dt_first": t[0] - tc, "cp_dt_center": (center[0] - tc) if center else float("nan"),
            "cp_x_first": cx[0], "cp_x_tc": cx[np.argmin(np.abs(t - tc))],
            "cp_y_first": obs[0][3]["box"][3],
            "cp_vx": slope(t[pre], cx[pre]) if pre.sum() >= 2 else slope(t, cx),
            "cp_vx_comp": slope(t[pre], cx_comp[pre]) if pre.sum() >= 2 else slope(t, cx_comp),
            "cp_vx_late": slope(t[late], cx[late]),
            "cp_growth": math.log((area[pre].max() if pre.any() else area.max()) / (area[0] + 1e-6) + 1e-6),
            "cp_curv": curv, "cp_dur": t[-1] - t[0], "cp_cls": MOVERS[obs[0][3]["cls"]],
            **shape_features(v, obs, t, tc)}


def shape_features(v, obs, t, tc):
    """(11/9 추가) 충돌 무렵 상대 박스 모양. 옆면이 보이면 가로로 길고(가로세로비 큼), 화면 옆에서 들이받으면 가장자리에 붙는다.
    진입 순서 학습 교차 예측 66.9% → 68.8% (아래 내 차 속도 특징과 함께)"""
    B = np.array([o[3]["box"] for o in obs])
    ar = (B[:, 2] - B[:, 0]) * v.W / np.maximum((B[:, 3] - B[:, 1]) * v.H, 1)
    near = (t >= tc - 1) & (t <= tc + 0.2)
    if not near.any():
        near = np.abs(t - tc) == np.abs(t - tc).min()
    pre = t <= tc
    j = int(np.argmin(np.abs(t - tc)))
    def slope(x, y):
        return float(np.polyfit(x, y, 1)[0]) if len(x) >= 2 and np.ptp(x) > 0 else float("nan")
    return {"cp_ar_tc": float(np.median(ar[near])), "cp_ar_first": float(ar[0]),
            "cp_ar_max": float(ar[pre].max() if pre.any() else ar.max()), "cp_ar_slope": slope(t[pre], ar[pre]),
            "cp_w_tc": float(B[j, 2] - B[j, 0]), "cp_h_tc": float(B[j, 3] - B[j, 1]), "cp_y2_tc": float(B[j, 3]),
            "cp_x1_tc": float(B[j, 0]), "cp_x2_tc": float(B[j, 2]), "cp_edge_tc": float(min(B[j, 0], 1 - B[j, 2])),
            "cp_vy_late": slope(t[near], B[near, 3])}


def ego_motion(v, kc):
    tc = v.t[kc]
    dx, mag, exp = v.flow[:, 0], v.flow[:, 2], v.flow[:, 3]
    pre3 = [k for k in window(v, tc - 3, tc)]
    pre_mv = [k for k in window(v, tc - 3, tc - 0.5)] or pre3
    post = [k for k in window(v, tc + 0.01, tc + 2)]
    cum = np.cumsum(dx)
    return {"yaw_total": float(dx.sum()), "yaw_pre3": float(dx[pre3].sum()),
            "yaw_post2": float(dx[post].sum()) if post else 0.0,
            "yaw_absmax": float(np.abs(cum).max()), "yaw_pos": float(dx[dx > 0].sum()), "yaw_neg": float(dx[dx < 0].sum()),
            "speed_pre": float(mag[pre_mv].mean()) if pre_mv else float("nan"),
            "speed_min_pre": float(mag[pre3].min()) if pre3 else float("nan"),
            "expand_pre": float(exp[pre_mv].mean()) if pre_mv else float("nan"),
            **speed_profile(v, tc)}


def speed_profile(v, tc):
    """(11/9 추가) 충돌 전 내 차 속도 변화. 먼저 들어간 차는 속도를 유지하고, 늦게 들어간 차는 줄였다가 들어가는 경우가 많다"""
    mag = v.flow[:, 2]
    def m(t0, t1):
        ks = window(v, t0, t1)
        return float(mag[ks].mean()) if ks else float("nan")
    s3, s1 = m(tc - 3, tc - 2), m(tc - 1, tc - 0.2)
    ks = window(v, tc - 4, tc)
    return {"spd_m3": s3, "spd_m1": s1, "spd_0": m(tc - 0.2, tc + 0.2), "spd_ratio": s1 / (s3 + 1e-3),
            "t_spd_min": float(v.t[ks][np.argmin(mag[ks])] - tc) if ks else float("nan")}


def pov_features(v, tc):
    """(11/9 추가) 시점(1인칭/3인칭) 판별용. 3인칭은 대부분 다른 차 블랙박스라 카메라가 움직이지만,
    충돌 순간 카메라가 흔들리지 않고, 충돌 뒤 급정거하지 않고, 화면에서 가장 큰 차가 작다."""
    near = set(window(v, tc - 2, tc + 1))
    pair, pair_area, amax, n_big = 0.0, 0.0, 0.0, []
    for k, (_, t, bs) in enumerate(v.frames):
        mv = [b for b in bs if b["cls"] in MOVERS and 0.002 < b["area"] < 0.7]
        if mv:
            amax = max(amax, max(b["area"] for b in mv))
        if k in near:
            n_big.append(sum(b["area"] > 0.01 for b in mv))
            for i in range(len(mv)):
                for j in range(i + 1, len(mv)):
                    u = C.iou(mv[i]["box"], mv[j]["box"])
                    if u > pair:
                        pair, pair_area = u, mv[i]["area"] + mv[j]["area"]
    dy, mag = v.flow[:, 1], v.flow[:, 2]
    def m(t0, t1):
        ks = window(v, t0, t1)
        return float(np.mean(mag[ks])) if ks else float("nan")
    w = window(v, tc - 0.5, tc + 0.5)
    dmag = np.abs(np.diff(mag))
    return {"pv_pair_iou": pair, "pv_pair_area": pair_area, "pv_area_max": amax,
            "pv_n_big": float(np.mean(n_big)) if n_big else float("nan"),
            "pv_shake": float(np.abs(dy[w]).max() / (np.median(np.abs(dy)) + 1e-3)) if w else float("nan"),
            "pv_jump": float(dmag[max(0, min(w) - 1):max(w)].max() / (np.median(dmag) + 1e-3)) if w and len(dmag) and max(w) > 0 else float("nan"),
            "pv_post_ratio": m(tc + 0.5, tc + 2) / (m(tc - 2, tc - 0.5) + 1e-3),
            "pv_dy_std": float(np.std(dy)), "pv_mag_std": float(np.std(mag)), "pv_mag_mean": float(np.mean(mag))}


def fit_picker(X, y):
    import lightgbm as lgb
    return lgb.train({"objective": "binary", "max_depth": 4, "num_leaves": 15, "learning_rate": 0.05,
                      "min_data_in_leaf": 20, "verbose": -1, "seed": 0}, lgb.Dataset(X, y), num_boost_round=300)


CAND_COLS = ["c_dt_near", "c_area_peak", "c_t_peak", "c_area_near", "c_frac_near", "c_len", "c_dt_first", "c_dt_last",
             "c_growth", "c_score", "c_cls", "c_y2_peak", "c_cx_peak", "c_dist_peak", "c_x_first",
             "c_rank_peak", "c_rel_peak", "c_rel_near", "c_n_cands"]


def biggest_at(v, tr, kc):
    """설계 기준선: 충돌 프레임에서 가장 큰 이동체 박스의 트랙"""
    bs = [b for b in v.frames[kc][2] if b["cls"] in MOVERS and b["tid"] >= 0 and b["tid"] in tr]
    return max(bs, key=lambda b: b["area"])["tid"] if bs else None


def prepare(rec, flow):
    """det.jsonl 한 줄 + 광류 한 줄 → 충돌 시각, 트랙, 상대 후보"""
    v = VideoDet(rec, flow)
    tr = v.tracks()
    kc, cs, amax, jmax = collision_time(v)
    return dict(v=v, tr=tr, kc=kc, coll=(cs, amax, jmax), cands=cand_features(v, tr, kc))


def pick_counterpart(d, model):
    """상대 차 트랙 id (후보가 없으면 None)"""
    if not d["cands"]:
        return None
    p = model.predict(np.array([[f[c] for c in CAND_COLS] for _, f in d["cands"]], float))
    return d["cands"][int(np.argmax(p))][0]


def feature_row(d, cp, extra=None):
    """영상 1개의 특징 dict. extra(정답 관련 열)는 cp_track_ids 다음에 넣는다 (features.csv 열 순서 유지)"""
    v, kc = d["v"], d["kc"]
    tc = float(v.t[kc])
    r = {"t_c": tc, "frame_c": v.frames[kc][0], "coll_score": d["coll"][0], "coll_area": d["coll"][1],
         "coll_jerk": d["coll"][2], "has_flow": int(v.has_flow), "n_cands": len(d["cands"]),
         "cp_track": cp if cp is not None else "",
         "cp_track_ids": "|".join(map(str, sorted({o[3]["tid0"] for o in d["tr"][cp]}))) if cp is not None else ""}
    r.update(extra or {})
    # (a) 신호등
    t_in = ego_entry_time(v)
    wins = {"all": range(len(v.frames)), "pre3": window(v, tc - 3, tc), "pre1": window(v, tc - 1, tc),
            "entry": window(v, t_in - 1.5, t_in + 0.5) if t_in is not None else []}
    for w, ks in wins.items():
        share, n = light_votes(v, ks)
        for c, x in share.items():
            r[f"light_{w}_{c}"] = x
        if w in ("all", "pre3"):
            r[f"light_{w}_n"] = n
    # (b) 내 차 진입
    r["has_crosswalk"] = int(t_in is not None)
    r["ego_entry_dt"] = nan_if_none(None if t_in is None else t_in - tc)
    # (c) 상대 트랙
    if cp is not None:
        f = track_features(v, d["tr"][cp], tc)
        r.update(f)
        r["cp_first_minus_entry"] = f["cp_dt_first"] - r["ego_entry_dt"] if t_in is not None else float("nan")
        r["cp_center_minus_entry"] = f["cp_dt_center"] - r["ego_entry_dt"] if t_in is not None else float("nan")
    # (d) 내 차 움직임
    r.update(ego_motion(v, kc))
    # (e) 시점 판별용
    r.update(pov_features(v, tc))
    # 출력용 충돌 시각 (특징 아님, train_attrs의 META)
    kr = collision_report(v)
    r["coll_report_t"] = float(v.t[kr])
    r["coll_report_frame"] = v.frames[kr][0]
    return r


def csv_value(x):
    """features.csv에 쓰는 값 (실수는 소수 넷째 자리, NaN은 빈칸). infer.py도 같은 값을 쓴다"""
    return round(x, 4) if isinstance(x, float) and not math.isnan(x) else ("" if isinstance(x, float) else x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", nargs="+", default=[os.path.join(C.HERE, "det", f) for f in
                                                  ("train_F1_F2.jsonl", "train_F2_F1.jsonl", "dev_F1.jsonl")])
    ap.add_argument("--flow", default=os.path.join(C.HERE, "flow.jsonl"))
    ap.add_argument("--party", default=os.path.join(C.HERE, "party.jsonl"))
    ap.add_argument("--out", default=os.path.join(C.HERE, "features.csv"))
    ap.add_argument("--models", default=os.path.join(C.HERE, "models"), help="상대 차 고르기 모델 저장 위치 (infer.py가 씀)")
    args = ap.parse_args()

    dets, flows, party = load_jsonl(args.det), load_jsonl([args.flow]), load_jsonl([args.party])
    splits, labels = C.load_splits(), C.load_labels()
    print(f"탐지 {len(dets)}개, 광류 {len(flows)}개, 당사자 라벨 {len(party)}개")

    # 1. 영상마다 충돌 시각과 상대 후보
    vids = {}
    for name, rec in dets.items():
        d = prepare(rec, flows.get(name))
        d["truth"], d["tiou"] = (match_truth(d["v"], d["tr"], party.get(name)) if splits.get(name) in ("train", "dev")
                                 else (None, 0.0))
        vids[name] = d

    # 2. 상대 트랙 고르기 모델 (학습 세트 5겹 교차 예측)
    def rows(names):
        X, y = [], []
        for n in names:
            d = vids[n]
            if d["truth"] is None or d["tiou"] < 0.3 or not any(t == d["truth"] for t, _ in d["cands"]):
                continue
            for tid, f in d["cands"]:
                X.append([f[c] for c in CAND_COLS])
                y.append(int(tid == d["truth"]))
        return np.array(X, float), np.array(y)

    train_names = [n for n in vids if splits.get(n) == "train"]
    models = {k: fit_picker(*rows([n for n in train_names if C.group_fold(n) != k])) for k in range(5)}
    models["all"] = fit_picker(*rows(train_names))
    os.makedirs(args.models, exist_ok=True)
    with open(os.path.join(args.models, "picker.txt"), "w", encoding="utf-8") as f:   # save_model은 한글 경로에 못 씀
        f.write(models["all"].model_to_string())
    with open(os.path.join(args.models, "picker.json"), "w", encoding="utf-8") as f:
        json.dump({"features": CAND_COLS, "merge_gap": MERGE_GAP, "merge_iou": MERGE_IOU, "min_score": MIN_SCORE}, f)

    hit = collections.Counter()
    out_rows = []
    for name in sorted(vids):
        d = vids[name]
        v, kc = d["v"], d["kc"]
        tc = float(v.t[kc])
        sp = splits.get(name, "")
        m = models[C.group_fold(name)] if sp == "train" else models["all"]
        cp = pick_counterpart(d, m)
        if d["truth"] is not None and d["tiou"] >= 0.3 and labels.get(name, {}).get("pov") == "1":
            gt = label_boxes(party.get(name))
            base = biggest_at(v, d["tr"], kc)
            hit[(sp, "정답 있음")] += 1
            hit[(sp, "맞음")] += cp == d["truth"]
            hit[(sp, "IoU≥0.5")] += cp is not None and track_label_iou(d["tr"][cp], gt) >= 0.5
            hit[(sp, "기준선 IoU≥0.5")] += base is not None and track_label_iou(d["tr"][base], gt) >= 0.5

        r = {"video_name": name, "split": sp, "pov": labels.get(name, {}).get("pov", ""),
             "ego": party.get(name, {}).get("ego", ""), "type": labels.get(name, {}).get("type", "")}
        r.update(feature_row(d, cp, extra={"cp_truth": d["truth"] if d["truth"] is not None else "",
                                           "cp_truth_iou": round(d["tiou"], 3)}))
        out_rows.append(r)

    cols = list(dict.fromkeys(k for r in out_rows for k in r))
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        for r in out_rows:
            w.writerow({k: csv_value(x) for k, x in r.items()})
    print(f"\n특징 {len(cols)}열, 영상 {len(out_rows)}개 → {args.out}")
    print("\n[상대 트랙 고르기] 1인칭 중 라벨 상대 차와 IoU 0.3 이상 트랙이 있는 영상 기준")
    print("  ID 일치 = 라벨과 가장 많이 겹치는 트랙을 고름 / IoU≥0.5 = 고른 트랙이 라벨 상대 차와 평균 IoU 0.5 이상 (설계 12.1 지표)")
    for sp in ("train", "dev"):
        n = hit[(sp, "정답 있음")]
        if n:
            print(f"  {sp:5s} n={n}  ID 일치 {hit[(sp, '맞음')] / n:.1%}  IoU≥0.5 {hit[(sp, 'IoU≥0.5')] / n:.1%}  "
                  f"(기준선: 충돌 프레임 최대 박스 IoU≥0.5 {hit[(sp, '기준선 IoU≥0.5')] / n:.1%})")


if __name__ == "__main__":
    main()
