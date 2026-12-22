"""Self-distillation (DINO / iBOT) with multi-crop, on a CNN and on a ViT.
Toy-sized (synthetic data, CPU, a few seconds). Three parts are swappable by config:

    - the views: groups of (transform pipeline, count). How a view is cropped is just
      the first transform of its pipeline;
    - the backbone: DINO trains any of them; the masked-patch loss ("ibot") needs a ViT;
    - the patch masking and the teacher's targets, by name.

Run with:
    python examples/15_dino_multicrop.py
"""
import torch
from torch.utils.data import Dataset

from optastra import Algorithm, Optimizer, Sample, Scheduler, Trainer, Transform, build_dataloader
from optastra.training.hooks import SchedulerHook, WeightDecayScheduleHook

NUM_IMAGES = 64
BATCH_SIZE = 16
STEPS = 12
STEPS_PER_EPOCH = NUM_IMAGES // BATCH_SIZE

# Two large views for teacher and student, four small ones for the student only.
# To crop differently, name another transform -- a built-in one, or your own registered one.
MULTI_CROP = [
    {"transforms": [("random_resized_crop", {"size": 32, "scale": (0.4, 1.0)}), "random_hflip"], "count": 2},
    {"transforms": [("random_crop", {"size": 16}), "random_hflip"], "count": 4},
]


class ToyImages(Dataset):
    """Unlabelled images: smooth random blobs."""

    def __init__(self, transform: Transform):
        g = torch.Generator().manual_seed(0)
        coarse = torch.randn(NUM_IMAGES, 3, 6, 6, generator=g)
        self.images = torch.nn.functional.interpolate(coarse, size=40, mode="bicubic")
        self.transform = transform

    def __len__(self) -> int:
        return NUM_IMAGES

    def __getitem__(self, idx: int) -> Sample:
        return self.transform(Sample(image=self.images[idx].clone()))


def pretrain(name: str, **config) -> None:
    torch.manual_seed(0)
    algo = Algorithm.create(
        name,
        # The defaults are the paper's: 65536 prototypes and schedules in ImageNet-sized epochs.
        head={"hidden_dim": 64, "bottleneck_dim": 32, "num_prototypes": 128},
        teacher_temp_warmup_steps=2 * STEPS_PER_EPOCH,
        freeze_prototypes_steps=1 * STEPS_PER_EPOCH,
        **config,
    )
    model = algo.build_model()
    loader = build_dataloader(
        ToyImages(Transform.create("multi_view", views=MULTI_CROP)), task=algo, batch_size=BATCH_SIZE, shuffle=True,
    )
    optimizer = Optimizer.create("adamw", model, lr=1e-3, weight_decay=0.04)
    scheduler = Scheduler.create("warmup_cosine", optimizer, total_steps=STEPS, warmup_steps=STEPS_PER_EPOCH)
    hooks = algo.hooks() + [SchedulerHook(scheduler), WeightDecayScheduleHook(0.04, 0.4)]
    trainer = Trainer(model, algo, optimizer, hooks=hooks, clip_grad_norm=3.0, device="cpu")
    trainer.train(loader, max_iter=STEPS)

    metrics = trainer.evaluate(loader)   # entropies near 1 (teacher) or 0 (marginal) mean collapse
    print(f"[{name:4s} {type(model.student_backbone).__name__:8s}] "
          + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))


def main() -> None:
    vit = ("vit_tiny", {"img_size": 32, "patch_size": 8, "depth": 2, "drop_path_rate": 0.1})
    pretrain("dino", backbone="resnet18")
    pretrain("dino", backbone=vit, teacher_targets="sinkhorn")
    pretrain("ibot", backbone=vit, koleo_weight=0.1, masker=("random_patch_mask", {"ratio": (0.2, 0.5)}))


if __name__ == "__main__":
    main()
