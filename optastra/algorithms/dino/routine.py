from __future__ import annotations
from dataclasses import dataclass, field
import math
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from ..base import Algorithm, build_encoder
from ..masking import PatchMasker
from .head import DINOHead, DINOHeadConfig, coerce_head_config
from .model import DINOModel
from .targets import TEACHER_TARGETS, EMACentering
from ...backbones.base import Backbone
from ...core.component_ref import ComponentRef, ComponentRefConfigMixin, component_field
from ...losses import koleo_loss, soft_cross_entropy
from ...necks.base import Neck
from ...optim.schedules import cosine_schedule, linear_warmup


__all__ = ["DINOTask", "DINOConfig"]


@dataclass
class DINOConfig(ComponentRefConfigMixin):
    """Defaults follow the DINO paper. Durations are in optimizer steps and assume its
    1250 steps per epoch (ImageNet, batch 1024): rescale them to your own epoch length."""

    # --- model (see DINOTask.build_model) ---
    backbone: ComponentRef = component_field(Backbone, default_name="vit_small")
    neck: ComponentRef | None = component_field(Neck, optional=True)   # None -> global_avg_pool for CNNs, none for ViTs
    head: DINOHeadConfig = field(default_factory=DINOHeadConfig)

    # --- views: the first `num_global_views` go to teacher and student, the rest to the student only ---
    num_global_views: int = 2

    # --- targets ---
    student_temp: float = 0.1
    teacher_temp: float = 0.07
    teacher_temp_start: float = 0.04         # warmed up linearly; starting above ~0.06 tends to collapse
    teacher_temp_warmup_steps: int = 37_500  # 30 epochs
    teacher_targets: str = field(default="centering", metadata={"choices": sorted(TEACHER_TARGETS)})
    center_momentum: float = 0.9             # "centering" only

    # --- teacher EMA: momentum follows a cosine schedule base -> final ---
    base_momentum: float = 0.996
    final_momentum: float = 1.0
    total_steps: int | None = None           # None -> the Trainer's max_iter

    # --- the prototypes get no gradient for the first steps, which stabilises the start ---
    freeze_prototypes_steps: int = 1250      # 1 epoch

    # --- loss = dino + patch_loss_weight * patch + koleo_weight * koleo ---
    patch_loss_weight: float = 0.0           # > 0: iBOT's masked-patch loss; needs a token backbone (ViT)
    masker: ComponentRef = component_field(PatchMasker, default_name="block_patch_mask")
    patch_head: DINOHeadConfig | None = None  # None -> patches share `head`
    koleo_weight: float = 0.0                # > 0: spread embeddings over the batch (DINOv2: 0.1)

    def __post_init__(self):
        super().__post_init__()
        self.head = coerce_head_config(self.head)
        if self.patch_head is not None:
            self.patch_head = coerce_head_config(self.patch_head)
        if self.teacher_targets not in TEACHER_TARGETS:
            raise ValueError(f"teacher_targets must be one of {sorted(TEACHER_TARGETS)}, got {self.teacher_targets!r}.")
        if self.num_global_views < 1:
            raise ValueError(f"num_global_views must be >= 1, got {self.num_global_views}.")
        if self.patch_loss_weight > 0 and (self.patch_head or self.head).norm == "batchnorm1d":
            raise ValueError(
                "The masked-patch loss needs a head without BatchNorm: the number of masked patches varies "
                "and can be zero. Set norm=None, or give `patch_head` its own config."
            )


class DINOTask(Algorithm):
    """
    DINO (Caron et al., 2021): the student predicts, from every view, the teacher's soft
    assignment of every *other* global view to a set of prototypes. Works with any backbone.

        algo = Algorithm.create("dino", backbone="convnext_tiny", freeze_prototypes_steps=500)
        model = algo.build_model()
        trainer = Trainer(model, algo, optimizer)

    Two optional terms: the masked-patch loss of iBOT (Zhou et al., 2022) for token backbones
    (`patch_loss_weight`; the "ibot" preset turns it on) and DINOv2's KoLeo regulariser
    (`koleo_weight`).

    The views come from the data pipeline, global ones first (see MultiViewTransform and
    ViewGroup). The Trainer updates the teacher after every optimizer step, and the
    step counter behind the schedules is part of every checkpoint.
    """
    collate = "multiview"

    def __init__(self, cfg: DINOConfig = DINOConfig()):
        self.cfg = cfg
        self.min_views = max(2, cfg.num_global_views)
        self.steps_done = 0   # optimizer steps taken so far -- drives every schedule

    def build_model(self) -> DINOModel:
        cfg = self.cfg
        backbone, neck, embed_dim = build_encoder(cfg.backbone, cfg.neck)
        kwargs: dict[str, Any] = {}
        if cfg.patch_loss_weight > 0:
            if cfg.patch_head is not None and backbone.out_spec.embed_dim is not None:
                kwargs["patch_head"] = DINOHead(backbone.out_spec.embed_dim, cfg.patch_head)
            elif backbone.out_spec.embed_dim not in (None, embed_dim):
                raise ValueError(
                    f"The neck changes the embedding size ({backbone.out_spec.embed_dim} -> {embed_dim}), so "
                    "patches cannot share `head`. Set `patch_head`."
                )
            kwargs["masker"] = cfg.masker.resolve(PatchMasker)
            kwargs["patch_targets"] = self._build_targets(cfg.patch_head or cfg.head)
        return DINOModel(
            backbone, neck, DINOHead(embed_dim, cfg.head), self._build_targets(cfg.head),
            num_global_views=cfg.num_global_views, **kwargs,
        )

    def _build_targets(self, head: DINOHeadConfig) -> torch.nn.Module:
        cls = TEACHER_TARGETS[self.cfg.teacher_targets]
        kwargs = {"momentum": self.cfg.center_momentum} if cls is EMACentering else {}
        return cls(head.num_prototypes, **kwargs)

    # --- schedules --------------------------------------------------------
    def momentum_at(self, step: int, total_steps: int | None) -> float:
        return cosine_schedule(self.cfg.base_momentum, self.cfg.final_momentum, step, total_steps)

    def teacher_temp_at(self, step: int) -> float:
        cfg = self.cfg
        return linear_warmup(cfg.teacher_temp_start, cfg.teacher_temp, step, cfg.teacher_temp_warmup_steps)

    def after_optimizer_step(self, state) -> None:
        model = getattr(state.model, "_orig_mod", state.model)   # unwrap torch.compile
        if not isinstance(model, DINOModel):
            raise TypeError(f"DINOTask expects a DINOModel, got {type(model).__name__}.")
        momentum = self.momentum_at(self.steps_done, self.cfg.total_steps or state.max_iter)
        model.update_teacher(momentum)
        if self.steps_done < self.cfg.freeze_prototypes_steps:
            # Zero gradients still advance Adam's step count, with an empty second moment: the first
            # updates after a long freeze would be several times too large. Forget them, as if skipped.
            for head in (model.student_head, model.student_patch_head):
                if head is not None:
                    state.optimizer.state.pop(head.prototypes, None)
        state.storage.put_scalar("dino_momentum", momentum)
        state.storage.put_scalar("dino_teacher_temp", self.teacher_temp_at(self.steps_done))
        self.steps_done += 1

    def state_dict(self) -> dict:
        return {"step": self.steps_done}

    def load_state_dict(self, state: dict) -> None:
        self.steps_done = state["step"]

    # --- step ---------------------------------------------------------------
    def validate_batch(self, batch: Mapping[str, Any], stage="train"):
        super().validate_batch(batch, stage)
        shapes = {tuple(v.shape) for v in batch["views"][:self.cfg.num_global_views]}
        if len(shapes) > 1:
            raise ValueError(
                f"The first num_global_views={self.cfg.num_global_views} views must have the same shape, got "
                f"{sorted(shapes)}. Order the view pipelines with the global views first."
            )

    def forward_model(self, model, inputs: list[torch.Tensor]) -> dict:
        return model(
            inputs,
            teacher_temp=self.teacher_temp_at(self.steps_done),
            freeze_prototypes=self.steps_done < self.cfg.freeze_prototypes_steps,
        )

    def validate_predictions(self, raw_preds: dict) -> None:
        required = {"student_logits", "teacher_probs", "student_embeddings"}
        if self.cfg.patch_loss_weight > 0:
            required |= {"student_patch_logits", "teacher_patch_probs", "patch_weights"}
        missing = required - raw_preds.keys()
        if missing:
            raise ValueError(f"DINOTask requires {sorted(missing)} from the model output.")

    def compute_losses(self, raw_preds: dict, targets) -> dict[str, torch.Tensor]:
        """The unweighted terms; `reduce_losses` applies the weights."""
        cfg = self.cfg
        student, teacher = raw_preds["student_logits"], raw_preds["teacher_probs"]
        num_global, batch_size = teacher.shape[:2]
        # mean over all (teacher view, student view) pairs, except a view with itself
        pairs = [(t, s) for s in range(student.shape[0]) for t in range(num_global) if t != s]
        # Sum the targets of each student view first: its log-softmax is then needed only once.
        dino = sum(
            soft_cross_entropy(student[s], sum(teacher[t] for t, s2 in pairs if s2 == s), cfg.student_temp).mean()
            for s in sorted({s for _, s in pairs})
        ) / len(pairs)
        losses = {"dino_loss": dino}

        if cfg.patch_loss_weight > 0:
            ce = soft_cross_entropy(raw_preds["student_patch_logits"], raw_preds["teacher_patch_probs"], cfg.student_temp)
            # mean over an image's masked patches, then over all global views (0 for an unmasked one)
            losses["patch_loss"] = (ce * raw_preds["patch_weights"]).sum() / (num_global * batch_size)
        if cfg.koleo_weight > 0:
            # per view: an image's own other view is not a neighbour to be pushed away
            losses["koleo_loss"] = sum(koleo_loss(view) for view in raw_preds["student_embeddings"])
        return losses

    def reduce_losses(self, losses: dict[str, torch.Tensor]) -> torch.Tensor:
        weights = {"patch_loss": self.cfg.patch_loss_weight, "koleo_loss": self.cfg.koleo_weight}
        return sum(weights.get(name, 1.0) * loss for name, loss in losses.items())

    def compute_metrics(self, raw_preds, targets) -> dict[str, float]:
        """
        Collapse monitors. Entropies are divided by log(num_prototypes), so they lie in [0, 1]:

        - dino_teacher_entropy: of each target. -> 1 means uniform targets (collapse).
        - dino_marginal_entropy: of the batch-averaged target. -> 0 means every image gets the
          same prototype (collapse). Small batches limit how high it can get.
        - dino_kl: KL(teacher || student) averaged over the same view pairs as the loss; the part
          of the loss the student can reduce.
          With BatchNorm backbones (ResNet) and multi-crop this and the validation loss are inflated: the
          student's running statistics mix global and local views. The teacher only sees global ones.
        - dino_embedding_std: of the L2-normalised backbone embedding over the batch; -> 0 is collapse.
        """
        def entropy(p: torch.Tensor) -> torch.Tensor:
            return -(p * p.clamp_min(1e-12).log()).sum(dim=-1)

        teacher = raw_preds["teacher_probs"].float()
        num_global, log_k = teacher.shape[0], math.log(teacher.shape[-1])
        loss = self.compute_losses(raw_preds, targets)["dino_loss"]
        embeddings = F.normalize(raw_preds["student_embeddings"].float(), dim=-1)
        # Every global view is a target equally often, so the mean teacher entropy is the loss's lower bound.
        return {
            "dino_teacher_entropy": (entropy(teacher).mean() / log_k).item(),
            "dino_marginal_entropy": (entropy(teacher.mean(dim=(0, 1))) / log_k).item(),
            "dino_kl": (loss - entropy(teacher).mean()).item(),
            "dino_embedding_std": embeddings.std(dim=1, correction=0).mean().item(),
        }


def ibot_config() -> DINOConfig:
    """iBOT: DINO plus the masked-patch loss, with one 8192-prototype head for both."""
    return DINOConfig(patch_loss_weight=1.0, head=DINOHeadConfig(num_prototypes=8192))


Algorithm.register(DINOTask, config=DINOConfig(), name="dino")
Algorithm.register(DINOTask, config=ibot_config(), name="ibot")
