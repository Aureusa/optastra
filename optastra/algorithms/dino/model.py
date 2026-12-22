from __future__ import annotations
import copy
from itertools import groupby

import torch
import torch.nn as nn

from ...backbones.base import Backbone
from ...necks.base import Neck
from ..base import encode_features
from ..masking import PatchMasker


__all__ = ["DINOModel"]


class DINOModel(nn.Module):
    """
    Student: backbone + neck + head, trained by backprop on every view.
    Teacher: a copy that sees only the global views and follows the student as an EMA
    (`update_teacher(m)`, called after every optimizer step -- see Task.after_optimizer_step).

    With a `masker`, the student additionally sees its global views with some patches
    replaced by `mask_token`, and predicts the teacher's output for the hidden patches.

    The teacher runs without dropout and stochastic depth, but its BatchNorm layers (if
    any) use batch statistics in training, like the student's. Their running statistics
    therefore come from the teacher's own forward passes and are not averaged.

    :param patch_head: head for the masked patches; None = share `head`.
    """

    def __init__(
            self,
            backbone: Backbone,
            neck: Neck | None,
            head: nn.Module,
            cls_targets: nn.Module,
            num_global_views: int = 2,
            masker: PatchMasker | None = None,
            patch_head: nn.Module | None = None,
            patch_targets: nn.Module | None = None,
        ):
        super().__init__()
        self.num_global_views = num_global_views
        self.student_backbone = backbone
        self.student_neck = neck
        self.student_head = head
        self.student_patch_head = patch_head
        self.teacher_backbone = copy.deepcopy(backbone)
        self.teacher_neck = copy.deepcopy(neck)
        self.teacher_head = copy.deepcopy(head)
        self.teacher_patch_head = copy.deepcopy(patch_head)
        for teacher in self._teacher_modules():
            teacher.requires_grad_(False)

        self.cls_targets = cls_targets
        self.masker = masker
        self.patch_targets = patch_targets
        if masker is not None:
            if not backbone.supports_patch_mask:
                raise ValueError(
                    f"{type(backbone).__name__} cannot mask patches, so it cannot be trained with the "
                    "masked-patch loss. Use a token backbone (e.g. a ViT), or set patch_loss_weight=0."
                )
            self.patch_stride = next(iter(backbone.out_spec.strides.values()))
            self.mask_token = nn.Parameter(torch.zeros(backbone.out_spec.embed_dim))
        self.train(self.training)

    # --- teacher ----------------------------------------------------------
    def _pairs(self) -> list[tuple[nn.Module, nn.Module]]:
        pairs = [
            (self.student_backbone, self.teacher_backbone), (self.student_neck, self.teacher_neck),
            (self.student_head, self.teacher_head), (self.student_patch_head, self.teacher_patch_head),
        ]
        return [(student, teacher) for student, teacher in pairs if student is not None]

    def _teacher_modules(self) -> list[nn.Module]:
        return [teacher for _, teacher in self._pairs()]

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """EMA step: teacher = momentum * teacher + (1 - momentum) * student, for every parameter."""
        for student, teacher in self._pairs():
            for p_s, p_t in zip(student.parameters(), teacher.parameters()):
                p_t.lerp_(p_s, 1.0 - momentum)

    def train(self, mode: bool = True) -> "DINOModel":
        super().train(mode)
        for teacher in self._teacher_modules():
            teacher.eval()   # no dropout / stochastic depth in the targets
            for m in teacher.modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm):
                    m.train(mode)
        return self

    # --- forward ----------------------------------------------------------
    def _sample_masks(self, images: torch.Tensor) -> torch.Tensor:
        grid = (images.shape[-2] // self.patch_stride, images.shape[-1] // self.patch_stride)
        return self.masker(images.shape[0], grid).to(images.device)

    def forward(
            self,
            views: list[torch.Tensor],
            teacher_temp: float,
            freeze_prototypes: bool = False,
            patch_masks: torch.Tensor | None = None,
        ) -> dict:
        """
        :param views: (B, C, H, W) tensors, the `num_global_views` global ones first. Global
            views share one size; the other views may have any sizes the backbone accepts.
        :param patch_masks: (num_global_views * B, num_patches) bool; None = draw from the masker.
        :return: with V views, G of them global, K prototypes and M masked patches in total:
            student_logits (V, B, K), teacher_probs (G, B, K), student_embeddings (G, B, D);
            with a masker also student_patch_logits and teacher_patch_probs (M, K), and
            patch_weights (M,), which sum to 1 over the masked patches of each image.
        """
        num_global, batch_size = self.num_global_views, views[0].shape[0]
        global_views = torch.cat(views[:num_global])
        use_patches = self.masker is not None
        if use_patches and patch_masks is None:
            patch_masks = self._sample_masks(global_views)

        out: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            pooled, feats = encode_features(self.teacher_backbone, self.teacher_neck, global_views)
            probs = self.cls_targets(self.teacher_head(pooled), teacher_temp)
            out["teacher_probs"] = probs.unflatten(0, (num_global, batch_size))
            if use_patches:
                head = self.teacher_head if self.teacher_patch_head is None else self.teacher_patch_head
                out["teacher_patch_probs"] = self.patch_targets(head(feats.patch_tokens[patch_masks]), teacher_temp)

        mask_kwargs = {"patch_mask": patch_masks, "mask_token": self.mask_token} if use_patches else {}
        global_pooled, feats = encode_features(self.student_backbone, self.student_neck, global_views, **mask_kwargs)
        embeddings = [global_pooled]
        # one backbone pass per run of equally sized views
        for _, group in groupby(views[num_global:], key=lambda v: v.shape):
            embeddings.append(encode_features(self.student_backbone, self.student_neck, torch.cat(list(group)))[0])
        logits = self.student_head(torch.cat(embeddings), freeze_prototypes)
        out["student_logits"] = logits.unflatten(0, (len(views), batch_size))
        out["student_embeddings"] = global_pooled.unflatten(0, (num_global, batch_size))

        if use_patches:
            # Also runs with zero masked patches: every parameter then still gets a (zero) gradient, as DDP needs.
            head = self.student_head if self.student_patch_head is None else self.student_patch_head
            out["student_patch_logits"] = head(feats.patch_tokens[patch_masks], freeze_prototypes)
            per_image = patch_masks.sum(dim=1, keepdim=True).clamp_min(1)
            out["patch_weights"] = (1.0 / per_image).expand_as(patch_masks)[patch_masks]
        return out
