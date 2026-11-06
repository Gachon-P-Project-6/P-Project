"""
M2용 학습 틀 (train_template.py)  -  "데이터 → VideoMAE → 예측 파일"이 처음부터 끝까지 연결된 기본 스크립트

이 파일을 복사해서 모델 부분(build_model, compute_loss)만 바꾸면 된다.
데이터 읽기, bias 보정, 학습 반복, 예측 파일 저장은 팀 공통 규칙대로 이미 들어 있다.
  - 데이터: dataset.ClipDataset (팀 공통 번호표 label_space.json 사용)
  - VideoMAE: 불러온 뒤 fix_videomae_qv_bias() 호출 ("12/12개 층"이 나오면 정상)
  - 결과: predictions/<방법이름>_dev_seed<번호>.csv  (PREDICTION_FORMAT.md 형식, AI Hub 유형 번호)
          → 이 파일을 구글 드라이브 predictions 폴더에 올리면 M1이 채점한다

기본 상태는 'B4 유형 직접 분류'(VideoMAE + 유형 97개 분류 헤드)다. 그대로 돌리면 B4 기준선이 된다.

필요한 것 (GPU PC):
    pip install -r requirements.txt -r requirements-train.txt
    pip install torch --index-url https://download.pytorch.org/whl/cu121   (CUDA 버전에 맞게)

사용법 (data_eval 폴더에서):
    먼저 시험 (노트북 CPU도 가능, 몇 분):
        python train_template.py --name test_run --limit 16 --epochs 1 --batch 2 --workers 0
        python run_all_eval.py --split dev --check-only        ← 형식 검사 통과하면 연결 완료
    실제 학습:
        python train_template.py --name b4 --seed 1
        python train_template.py --name b4 --seed 2
        python train_template.py --name b4 --seed 3
    테스트 예측 (모델·설정 확정 뒤 한 번만):
        python train_template.py --name b4 --seed 1 --predict-only --predict-test

결과:
    runs/<name>_seed<seed>/best.pt, log.csv, config.json
    predictions/<name>_dev_seed<seed>.csv   (--predict-test면 _test_ 도)

※ --limit로 만든 시험 예측 파일은 영상이 빠져 있어 run_all_eval.py 형식 검사에서 '빠진 영상'으로 나오는 게 정상이다.
"""
import argparse, csv, json, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dataset import ClipDataset, LabelSpace, write_predictions, IGNORE  # noqa: E402


# ======================================================================
# ▼▼▼ 여기부터 모델 부분: 제안 방법에 맞게 바꾸세요 ▼▼▼
# ======================================================================

def build_model(args, ls):
    """모델을 만들어 돌려준다. 반드시 fix_videomae_qv_bias()를 부른다."""
    from transformers import VideoMAEForVideoClassification
    from videomae_utils import fix_videomae_qv_bias

    model = VideoMAEForVideoClassification.from_pretrained(
        args.checkpoint, num_labels=ls.n_types, ignore_mismatched_sizes=True)
    fix_videomae_qv_bias(model, args.checkpoint)     # ← 빼면 오류 없이 성능만 떨어짐
    return model


def forward(model, batch, device):
    """배치를 넣어 유형 로짓 (B, 97)을 돌려준다. 여러 헤드를 쓰면 dict로 돌려도 된다."""
    x = batch["pixel_values"].to(device, non_blocking=True)       # (B, 16, 3, 224, 224)
    return model(pixel_values=x).logits


def compute_loss(out, batch, device, loss_fn):
    """학습 손실. 정답이 없는 항목은 -100이라 ignore_index로 빠진다."""
    y = batch["type"].to(device)
    return loss_fn(out.float(), y)


def to_type_probs(out):
    """forward 결과 → 유형 확률 (B, 97). write_predictions가 AI Hub 유형 번호로 바꿔 저장한다."""
    import torch
    return torch.softmax(out.float(), dim=-1)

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


def predict(model, loader, device, amp):
    import numpy as np
    import torch
    model.eval()
    probs, names, ys = [], [], []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                out = forward(model, batch, device)
            probs.append(to_type_probs(out).cpu().numpy())
            names += list(batch["video_name"])
            ys.append(batch["type"].numpy())
    return np.concatenate(probs), names, np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="방법 이름 (예측 파일 이름이 됨: proposed, b4 등)")
    ap.add_argument("--frames", default=os.path.join(HERE, "frames"))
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
    args = ap.parse_args()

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

    run_dir = os.path.join(HERE, "runs", f"{args.name}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    model = build_model(args, ls)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)
    dev_loader = dl(dev_ds, False)
    best_path = os.path.join(run_dir, "best.pt")

    if not args.predict_only:
        train_loader = dl(train_ds, True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps = args.epochs * max(1, len(train_loader) // args.accum)
        sched = get_cosine_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=IGNORE)
        best_acc = -1.0
        with open(os.path.join(run_dir, "log.csv"), "w", newline="", encoding="utf-8-sig") as flog:
            wlog = csv.writer(flog)
            wlog.writerow(["epoch", "train_loss", "dev_top1", "minutes"])
            t0 = time.time()
            for ep in range(1, args.epochs + 1):
                model.train()
                total, nb = 0.0, 0
                opt.zero_grad(set_to_none=True)
                for step, batch in enumerate(train_loader, 1):
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        loss = compute_loss(forward(model, batch, device), batch, device, loss_fn) / args.accum
                    scaler.scale(loss).backward()
                    if step % args.accum == 0 or step == len(train_loader):
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()
                        opt.zero_grad(set_to_none=True)
                        sched.step()
                    total += loss.item() * args.accum
                    nb += 1
                    if step % 50 == 0:
                        print(f"  epoch {ep} step {step}/{len(train_loader)} loss {total / nb:.4f}")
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
    targets = [("dev", dev_loader)]
    if args.predict_test:
        targets.append(("test", dl(mk("test", False), False)))
    for split, loader in targets:
        probs, names, _ = predict(model, loader, device, amp)
        path = os.path.join(HERE, "predictions", f"{args.name}_{split}_seed{args.seed}.csv")
        write_predictions(path, names, probs, ls)
        print(f"예측 저장: {path}  → 구글 드라이브 predictions 폴더에 올려 주세요")


if __name__ == "__main__":
    main()
