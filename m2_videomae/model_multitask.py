"""공유 VideoMAE Backbone을 사용하는 6개 과제 분류 모델."""

import torch
from torch import nn
from transformers import VideoMAEForVideoClassification

from data_eval.dataset import LabelSpace
from data_eval.videomae_utils import fix_videomae_qv_bias


DEFAULT_CHECKPOINT = "MCG-NJU/videomae-base-finetuned-kinetics"


class MultiTaskVideoMAE(nn.Module):
    """
    공유 VideoMAE Backbone과 과제별 분류 Head로 구성된 모델.

    입력:
        pixel_values: (B, T, C, H, W)
        기본 설정: (B, 16, 3, 224, 224)

    출력:
        클래스별 logits를 담은 dictionary.

        place:      (B, 장소 클래스 수)
        feature:    (B, 특징 클래스 수)
        a_progress: (B, A 진행 클래스 수)
        b_progress: (B, B 진행 클래스 수)
        type:       (B, 사고 유형 클래스 수)
        pov:        (B, 2)

    주의:
        출력은 확률이나 원본 라벨 코드가 아닌 logits다.
        pov의 클래스 순서는 0=1인칭, 1=3인칭이다.
    """

    def __init__(
        self,
        label_space: LabelSpace,
        checkpoint: str = DEFAULT_CHECKPOINT,
    ):
        super().__init__()

        # 1. 사전학습된 VideoMAE 분류 모델을 불러온다.
        pretrained = VideoMAEForVideoClassification.from_pretrained(
            checkpoint,
        )

        # 2. 기존 파라미터 이름을 유지한 상태에서 bias를 보정한다.
        expected_bias_layers = sum(
            name.endswith("attention.attention.query.bias")
            for name, _ in pretrained.named_parameters()
        )

        fixed_layers = fix_videomae_qv_bias(
            pretrained,
            checkpoint,
        )

        if (
            expected_bias_layers > 0
            and fixed_layers != expected_bias_layers
        ):
            raise RuntimeError(
                "VideoMAE bias correction was incomplete: "
                f"{fixed_layers}/{expected_bias_layers} layers. "
                "Check checkpoint keys and Transformers compatibility."
            )

        # 3. Backbone과 정규화를 가져온다.
        # 기존 행동 분류용 classifier는 사용하지 않는다.
        self.backbone = pretrained.videomae
        self.fc_norm = pretrained.fc_norm
        self.config = pretrained.config
        self.checkpoint = checkpoint

        # 4. 과제별 출력 클래스 수를 정의한다.
        self.num_classes = {
            "place": label_space.n_values("place"),
            "feature": label_space.n_values("feature"),
            "a_progress": label_space.n_values("a_progress"),
            "b_progress": label_space.n_values("b_progress"),
            "type": label_space.n_types,
            "pov": 2,
        }

        hidden_size = self.config.hidden_size

        # 5. 내부 모듈 이름에는 "_head"를 붙인다.
        # "type"이라는 이름이 nn.Module.type()과 충돌하는 것을 방지한다.
        self.heads = nn.ModuleDict({
            f"{task}_head": nn.Linear(hidden_size, num_classes)
            for task, num_classes in self.num_classes.items()
        })

        # 6. 새 Head만 초기화한다.
        # 사전학습된 Backbone과 fc_norm은 다시 초기화하지 않는다.
        for head in self.heads.values():
            nn.init.trunc_normal_(
                head.weight,
                std=self.config.initializer_range,
            )
            nn.init.zeros_(head.bias)

    def forward(
        self,
        pixel_values: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """영상 배치에서 6개 과제의 logits를 계산한다."""

        if pixel_values.ndim != 5:
            raise ValueError(
                "Expected input shape (B, T, C, H, W), "
                f"got {tuple(pixel_values.shape)}"
            )

        # Backbone은 영상 배치에 대해 한 번만 실행한다.
        outputs = self.backbone(
            pixel_values=pixel_values,
            return_dict=True,
        )

        # (B, 토큰 수, hidden_size)
        tokens = outputs.last_hidden_state

        # 기존 VideoMAE 분류 모델의 pooling 방식을 유지한다.
        if self.fc_norm is not None:
            features = tokens.mean(dim=1)
            features = self.fc_norm(features)
        else:
            features = tokens[:, 0]

        # 내부 Head 이름과 외부 출력 키를 구분한다.
        # 예: 내부 "type_head" -> 외부 출력 "type"
        logits = {
            task: self.heads[f"{task}_head"](features)
            for task in self.num_classes
        }

        return logits

    def enable_gradient_checkpointing(self):
        """학습 중 중간 결과를 재계산해 GPU 메모리를 절약한다."""
        self.backbone.gradient_checkpointing_enable()