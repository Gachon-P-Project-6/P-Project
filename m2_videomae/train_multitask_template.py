"""
train_template.py를 6개 헤드의 다중 과제 학습으로 확장한 코드입니다.
학습: place, feature, a_progress, b_progress, type, pov별 평균 교차 엔트로피를
동일한 가중치로 합산합니다. 정답이 모두 IGNORE인 과제는 건너뜁니다.
검증 및 모델 선택: 조합 디코딩 전 type 헤드의 개발 세트 Top-1 정확도를 사용합니다.
CSV: type 헤드의 softmax Top-3만 저장하며 조합 디코딩은 적용하지 않습니다.
NPZ 및 메타데이터 JSON: 추후 디코딩과 M3 보정에 사용할 6개 헤드의 정보를 저장합니다.
저장 위치: m2_videomae/runs/<name>_seed<seed>/ 및 m2_videomae/predictions/.
이전 실험 결과를 덮어쓰지 않도록 새로운 --name을 사용하세요.

프로젝트 루트에서 실행:
    python m2_videomae/train_multitask_template.py --name m2_template --seed 1
    python m2_videomae/train_multitask_template.py --name m2_template --seed 1 --predict-only

best.pt에는 model.state_dict()만 저장됩니다. 예측은 이 코드의 --predict-only를 사용하세요.
predict_multitask.py에서 요구하는 체크포인트 형식과는 다릅니다.
"""
import argparse, csv, json, math, os, random, sys, time
from itertools import islice

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from data_eval.dataset import ClipDataset, LabelSpace, write_predictions, IGNORE  # noqa: E402


# ======================================================================
# ▼▼▼ 여기부터 모델 부분: 제안 방법에 맞게 바꾸세요 ▼▼▼
# ======================================================================

def build_model(args, ls):
    """Build the shared VideoMAE with six heads; constructor fixes biases."""
    from m2_videomae.model_multitask import MultiTaskVideoMAE
    return MultiTaskVideoMAE(label_space=ls, checkpoint=args.checkpoint)


TASKS = ("place", "feature", "a_progress", "b_progress", "type", "pov")


def forward(model, batch, device):
    """Return a dictionary of six task logits."""
    x = batch["pixel_values"].to(device, non_blocking=True)
    return model(pixel_values=x)


def compute_loss(out, batch, device, loss_fn, valid_counts=None):
    """Normalize summed CE by each task's valid count in the accumulation group."""
    loss = out["type"].float().sum() * 0.0
    for task in TASKS:
        target = batch[task].to(device, non_blocking=True)
        valid = target != IGNORE
        if valid.any():
            count = valid_counts[task] if valid_counts is not None else int(valid.sum().item())
            loss = loss + loss_fn(out[task].float()[valid], target[valid]) / count
    return loss


def to_type_probs(out):
    """Validation and CSV use only type-head probabilities (B, 97)."""
    import torch
    return torch.softmax(out["type"].float(), dim=-1)

# ======================================================================
# ▲▲▲ 모델 부분 끝. 아래는 바꾸지 않아도 됨 ▲▲▲
# ======================================================================


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def predict(model, loader, device, amp, collect_all=False):
    import numpy as np
    import torch
    model.eval()
    probs, names, ys = [], [], []
    task_probs = {task: [] for task in TASKS} if collect_all else None
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = forward(model, batch, device)
            probs.append(to_type_probs(out).cpu().numpy())
            if collect_all:
                for task in TASKS:
                    task_probs[task].append(torch.softmax(out[task].float(), dim=-1).cpu().numpy())
            names += list(batch["video_name"])
            ys.append(batch["type"].numpy())
    result = (np.concatenate(probs), names, np.concatenate(ys))
    if collect_all:
        return (*result, {task: np.concatenate(values) for task, values in task_probs.items()})
    return result


def save_prediction_bundle(path, names, probabilities, ls, args, split, best_path, amp):
    """Save raw type CSV and decoder-compatible six-head NPZ/metadata."""
    import numpy as np

    if not names or len(names) != len(set(names)):
        raise ValueError("Expected nonempty, unique video names.")
    classes = {**ls.elements, "type": ls.types, "pov": [1, 3]}
    arrays = {"video_names": np.asarray(names, dtype=str)}
    for task in TASKS:
        p = np.asarray(probabilities[task], dtype=np.float32)
        if p.shape != (len(names), len(classes[task])):
            raise ValueError(f"Invalid probability shape for {task}: {p.shape}")
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
            raise ValueError(f"Invalid probabilities for {task}.")
        arrays[f"{task}_probs"] = p
        arrays[f"{task}_classes"] = np.asarray(classes[task], dtype=np.int64)

    stem = os.path.splitext(path)[0]
    npz_path, metadata_path = stem + ".npz", stem + "_metadata.json"
    with open(os.path.join(os.path.dirname(best_path), "config.json"), encoding="utf-8") as f:
        train_config = json.load(f)
    metadata = {
        "checkpoint": os.path.abspath(best_path),
        "pretrained_checkpoint": args.checkpoint,
        "method": args.name, "split": split, "seed": args.seed,
        "n_videos": len(names), "label_space": ls.d,
        "prediction_basis": "raw_type_head", "combo_decoding": False,
        "m3_correction": False, "amp": amp,
        "train_config": train_config,
        "inference_config": vars(args),
        "csv_path": os.path.abspath(path), "npz_path": os.path.abspath(npz_path),
    }
    write_predictions(path, names, probabilities["type"], ls)
    np.savez_compressed(npz_path, **arrays)
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print(f"Saved probabilities: {npz_path}")
    print(f"Saved metadata: {metadata_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="방법 이름 (예측 파일 이름이 됨: proposed, b4 등)")
    ap.add_argument("--frames", default=os.path.join(os.path.dirname(HERE), "data_eval", "frames"))
    ap.add_argument("--checkpoint", default="MCG-NJU/videomae-base-finetuned-kinetics")
    ap.add_argument("--resize", default="squash", choices=["squash", "pad", "center"])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="실질 배치 = batch x accum")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true", help="GPU 메모리가 부족하면 켬 (느려짐)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 학습·개발 영상을 N개로 줄임")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--predict-only", action="store_true", help="학습 없이 best.pt로 예측만")
    ap.add_argument("--test-only", action="store_true", help="--predict-only와 함께 사용: dev를 건너뛰고 test만 예측")
    args = ap.parse_args()
    if args.test_only and not args.predict_only:
        ap.error("--test-only는 --predict-only와 함께 사용하세요.")

    run_dir = os.path.join(HERE, "runs", f"{args.name}_seed{args.seed}")
    config_path = os.path.join(run_dir, "config.json")
    if args.predict_only:
        with open(config_path, encoding="utf-8") as f:
            train_config = json.load(f)
        # 모델과 전처리는 학습 설정을 복원하고 예측 실행 옵션은 유지한다.
        args.checkpoint = train_config["checkpoint"]
        args.resize = train_config["resize"]

    import torch
    from transformers import get_cosine_schedule_with_warmup

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    if device.type != "cuda":
        print("[주의] GPU가 없습니다. CPU로는 매우 느리니 --limit로 시험만 하세요.")

    ls = LabelSpace.load()
    mk = lambda split, aug: ClipDataset(split, ls, frames_dir=args.frames, resize=args.resize,
                                        train_aug=aug, limit=args.limit, seed=args.seed)
    train_ds, dev_ds = mk("train", True), mk("dev", False)
    print(f"학습 {len(train_ds)} / 개발 {len(dev_ds)} 영상, 유형 {ls.n_types}개")

    dl = lambda ds, shuffle: torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=shuffle, num_workers=args.workers,
        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)

    if not args.predict_only:
        os.makedirs(run_dir, exist_ok=True)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(vars(args), f, ensure_ascii=False, indent=2)

    model = build_model(args, ls)
    if args.grad_ckpt:
        model.enable_gradient_checkpointing()
    model.to(device)
    dev_loader = dl(dev_ds, False)
    best_path = os.path.join(run_dir, "best.pt")

    if not args.predict_only:
        train_loader = dl(train_ds, True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps = args.epochs * math.ceil(len(train_loader) / args.accum)
        sched = get_cosine_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE, reduction="sum")
        best_acc = -1.0
        with open(os.path.join(run_dir, "log.csv"), "w", newline="", encoding="utf-8-sig") as flog:
            wlog = csv.writer(flog)
            wlog.writerow(["epoch", "train_loss", "dev_top1", "minutes"])
            t0 = time.time()
            for ep in range(1, args.epochs + 1):
                model.train()
                total, nb = 0.0, 0
                opt.zero_grad(set_to_none=True)
                iterator = iter(train_loader)
                num_groups = math.ceil(len(train_loader) / args.accum)
                for group_index in range(1, num_groups + 1):
                    group = list(islice(iterator, args.accum))
                    valid_counts = {
                        task: sum(int((batch[task] != IGNORE).sum().item()) for batch in group)
                        for task in TASKS
                    }
                    group_loss = 0.0
                    for batch in group:
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                            loss = compute_loss(forward(model, batch, device), batch, device, loss_fn, valid_counts)
                        scaler.scale(loss).backward()
                        group_loss += loss.item()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    total += group_loss
                    nb += 1
                    if group_index % 50 == 0:
                        print(f"  epoch {ep} update {group_index}/{num_groups} loss {total / nb:.4f}")
                probs, _, ys = predict(model, dev_loader, device, amp)
                ok = ys != IGNORE
                acc = float((probs.argmax(1)[ok] == ys[ok]).mean()) if ok.any() else 0.0
                mins = (time.time() - t0) / 60
                wlog.writerow([ep, round(total / max(nb, 1), 4), round(acc, 4), round(mins, 1)])
                flog.flush()
                print(f"epoch {ep}: train_loss {total / max(nb, 1):.4f}  dev_top1 {acc:.4f}  ({mins:.1f}분)")
                if acc > best_acc:
                    best_acc = acc
                    torch.save(model.state_dict(), best_path)
        print(f"최고 개발 Top-1 {best_acc:.4f} → {best_path}")

    model.load_state_dict(torch.load(best_path, map_location=device))
    targets = [] if args.test_only else [("dev", dev_loader)]
    if args.predict_test or args.test_only:
        targets.append(("test", dl(mk("test", False), False)))
    for split, loader in targets:
        _, names, _, probabilities = predict(model, loader, device, amp, collect_all=True)
        path = os.path.join(HERE, "predictions", f"{args.name}_{split}_seed{args.seed}.csv")
        save_prediction_bundle(path, names, probabilities, ls, args, split, best_path, amp)
        print(f"예측 저장: {path}  → 구글 드라이브 predictions 폴더에 올려 주세요")


if __name__ == "__main__":
    main()
