"""
B3 공식 방식 재현 - 요소 1개를 분류하는 VideoMAE 학습 (train_element.py)

AI Hub 공식 모델은 4개 요소(사고 장소, 장소 특징, A 진행, B 진행)를 각각 따로 분류한 뒤
조합해서 사고 유형을 정한다. 이 스크립트는 그중 요소 1개를 학습한다. 4번 돌린 뒤 combine.py로 합친다.

공정한 비교를 위해 M2(제안 방법)와 같은 VideoMAE, 같은 전처리, 같은 학습 예산을 쓴다.
예산(에폭, 학습률 탐색 범위)은 10주차 1차 점검에서 팀이 정한 값으로 맞춘다.

필요한 것 (GPU PC):
    pip install torch --index-url https://download.pytorch.org/whl/cu121   (CUDA 버전에 맞게)
    pip install transformers pillow numpy

사용법 (m1_데이터평가 폴더에서):
    python b3_official/train_element.py --element place --frames frames --seed 1
    python b3_official/train_element.py --element feature --frames frames --seed 1
    python b3_official/train_element.py --element a --frames frames --seed 1
    python b3_official/train_element.py --element b --frames frames --seed 1

    먼저 시험: --limit 64 --epochs 1   (영상 64개로 1에폭, 코드가 도는지만 확인)
    테스트 예측: 12/1 이후 --predict-test 를 붙여서 저장된 best 모델로 테스트 확률을 만든다.
                 (python b3_official/train_element.py --element place --seed 1 --predict-only --predict-test)

결과:
    runs/b3/<element>_seed<seed>/best.pt            개발 세트 정확도가 가장 높은 에폭의 가중치
    runs/b3/<element>_seed<seed>/probs_dev.npz      개발 세트 확률 (combine.py 입력)
    runs/b3/<element>_seed<seed>/probs_test.npz     테스트 확률 (--predict-test 시)
    runs/b3/<element>_seed<seed>/log.csv            에폭별 손실·정확도
"""
import argparse, csv, json, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, element_classes, load_split, make_dataset  # noqa: E402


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
    probs, ys = [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits = model(pixel_values=x).logits
            probs.append(torch.softmax(logits.float(), dim=-1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--element", required=True, choices=["place", "feature", "a", "b"])
    ap.add_argument("--frames", default=os.path.join(ROOT, "frames"))
    ap.add_argument("--labels", default=os.path.join(ROOT, "labels.csv"))
    ap.add_argument("--splits", default=os.path.join(ROOT, "splits", "v1"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "b3"))
    ap.add_argument("--checkpoint", default="MCG-NJU/videomae-base-finetuned-kinetics",
                    help="사전학습 가중치 (SSv2: MCG-NJU/videomae-base-finetuned-ssv2). M2와 같은 것을 쓴다.")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation (실질 배치 = batch x accum)")
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--grad-ckpt", action="store_true", help="메모리가 부족하면 켠다 (느려짐)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 학습·개발 영상을 N개로 줄임")
    ap.add_argument("--predict-test", action="store_true")
    ap.add_argument("--predict-only", action="store_true", help="학습 없이 best.pt로 예측만")
    args = ap.parse_args()

    import torch
    from transformers import VideoMAEForVideoClassification, get_cosine_schedule_with_warmup

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    if device.type != "cuda":
        print("[주의] GPU가 없습니다. CPU로는 매우 느리니 --limit로 시험만 하세요.")

    train_rows = load_split("train", args.labels, args.splits)
    dev_rows = load_split("dev", args.labels, args.splits)
    classes = element_classes(train_rows, args.element)  # 클래스 정의는 항상 전체 학습 세트 기준
    if args.limit:
        rnd = random.Random(args.seed)
        train_rows = rnd.sample(train_rows, min(args.limit, len(train_rows)))
        dev_rows = dev_rows[: args.limit]

    run_dir = os.path.join(args.out, f"{args.element}_seed{args.seed}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**vars(args), "classes": classes, "n_train": len(train_rows), "n_dev": len(dev_rows)},
                  f, ensure_ascii=False, indent=2)
    print(f"요소 {args.element}: 클래스 {len(classes)}개, 학습 {len(train_rows)} / 개발 {len(dev_rows)}")

    model = VideoMAEForVideoClassification.from_pretrained(
        args.checkpoint, num_labels=len(classes), ignore_mismatched_sizes=True,
        id2label={i: str(c) for i, c in enumerate(classes)}, label2id={str(c): i for i, c in enumerate(classes)})
    # 최신 transformers에서 어텐션 bias가 안 들어오는 문제 보정 (videomae_utils.py 참고)
    sys.path.insert(0, ROOT)
    from videomae_utils import fix_videomae_qv_bias
    fix_videomae_qv_bias(model, args.checkpoint)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)

    dl = lambda rows, train: torch.utils.data.DataLoader(
        make_dataset(rows, args.element, classes, args.frames, train=train), batch_size=args.batch,
        shuffle=train, num_workers=args.workers, pin_memory=device.type == "cuda", drop_last=False,
        persistent_workers=args.workers > 0)
    dev_loader = dl(dev_rows, False)
    best_path = os.path.join(run_dir, "best.pt")

    if not args.predict_only:
        train_loader = dl(train_rows, True)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        steps = args.epochs * max(1, len(train_loader) // args.accum)
        sched = get_cosine_schedule_with_warmup(opt, int(steps * args.warmup), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-100)
        best_acc = -1.0
        with open(os.path.join(run_dir, "log.csv"), "w", newline="", encoding="utf-8-sig") as flog:
            wlog = csv.writer(flog)
            wlog.writerow(["epoch", "train_loss", "dev_acc", "minutes"])
            t0 = time.time()
            for ep in range(1, args.epochs + 1):
                model.train()
                total, nb = 0.0, 0
                opt.zero_grad(set_to_none=True)
                for step, (x, y, _) in enumerate(train_loader, 1):
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                        loss = loss_fn(model(pixel_values=x).logits.float(), y) / args.accum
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
                probs, ys = predict(model, dev_loader, device, amp)
                acc = float((probs.argmax(1) == ys).mean())
                mins = (time.time() - t0) / 60
                wlog.writerow([ep, round(total / max(nb, 1), 4), round(acc, 4), round(mins, 1)])
                flog.flush()
                print(f"epoch {ep}: train_loss {total / max(nb, 1):.4f}  dev_acc {acc:.4f}  ({mins:.1f}분)")
                if acc > best_acc:
                    best_acc = acc
                    torch.save(model.state_dict(), best_path)
        print(f"최고 개발 정확도 {best_acc:.4f} → {best_path}")

    import numpy as np
    model.load_state_dict(torch.load(best_path, map_location=device))
    targets = [("dev", dev_rows, dev_loader)]
    if args.predict_test:
        test_rows = load_split("test", args.labels, args.splits)
        targets.append(("test", test_rows, dl(test_rows, False)))
    for split, rows, loader in targets:
        probs, _ = predict(model, loader, device, amp)
        np.savez_compressed(os.path.join(run_dir, f"probs_{split}.npz"), probs=probs.astype("float32"),
                            names=np.array([r["video_name"] for r in rows]), classes=np.array(classes))
        print(f"저장: {os.path.join(run_dir, f'probs_{split}.npz')}")


if __name__ == "__main__":
    main()
