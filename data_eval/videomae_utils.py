"""
VideoMAE 사전학습 가중치 보정 (videomae_utils.py) - M2·B1·B3·B4 공통

문제:
    최신 transformers(5.x)에서 MCG-NJU/videomae-* 가중치를 불러오면 어텐션 bias가 이렇게 나온다.
        videomae.encoder.layer.*.attention.attention.q_bias / v_bias        UNEXPECTED
        videomae.encoder.layer.*.attention.attention.query.bias / key.bias / value.bias   MISSING
    저장 파일은 q_bias, v_bias라는 이름인데 모델은 query.bias, value.bias를 찾기 때문이다.
    그대로 두면 12개 층의 bias가 사전학습 값이 아니라 새로 초기화된 값으로 학습이 시작된다.

해결:
    from_pretrained 다음에 fix_videomae_qv_bias(model, checkpoint)를 부르면
    저장 파일의 q_bias → query.bias, v_bias → value.bias로 복사하고 key.bias는 0으로 둔다
    (원래 VideoMAE는 key에 bias가 없다). 이미 제대로 불러온 버전(4.x)에서는 아무것도 하지 않는다.

사용:
    model = VideoMAEForVideoClassification.from_pretrained(ckpt, num_labels=..., ignore_mismatched_sizes=True)
    fix_videomae_qv_bias(model, ckpt)
"""
import glob, os


def _load_checkpoint_tensors(checkpoint):
    """체크포인트의 가중치를 dict로 읽는다 (로컬 폴더 또는 Hugging Face 이름)"""
    from huggingface_hub import hf_hub_download
    if os.path.isdir(checkpoint):
        files = glob.glob(os.path.join(checkpoint, "*.safetensors")) or glob.glob(os.path.join(checkpoint, "pytorch_model*.bin"))
    else:
        files = []
        for name in ("model.safetensors", "pytorch_model.bin"):
            try:
                files = [hf_hub_download(checkpoint, name)]
                break
            except Exception:
                continue
    sd = {}
    for f in files:
        if f.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd.update(load_file(f))
        else:
            import torch
            sd.update(torch.load(f, map_location="cpu"))
    return sd


def fix_videomae_qv_bias(model, checkpoint, verbose=True):
    import torch
    params = dict(model.named_parameters())
    targets = [n for n in params if n.endswith("attention.attention.query.bias")]
    if not targets:
        if verbose:
            print("[videomae] 모델에 query.bias가 없음 → 이 transformers 버전은 보정 필요 없음")
        return 0
    sd = _load_checkpoint_tensors(checkpoint)
    fixed = 0
    with torch.no_grad():
        for qname in targets:
            prefix = qname[: -len("query.bias")]          # ...attention.attention.
            q, v = sd.get(prefix + "q_bias"), sd.get(prefix + "v_bias")
            if q is None or v is None:
                continue
            params[qname].copy_(q.to(params[qname].dtype))
            params[prefix + "value.bias"].copy_(v.to(params[prefix + "value.bias"].dtype))
            if prefix + "key.bias" in params:
                params[prefix + "key.bias"].zero_()
            fixed += 1
    if verbose:
        print(f"[videomae] 어텐션 bias 보정: {fixed}/{len(targets)}개 층 (q_bias→query.bias, v_bias→value.bias, key.bias=0)")
    return fixed
