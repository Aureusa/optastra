"""Pretrain a backbone without labels, then train a classifier that starts from it.
Toy-sized, but the same shape as a real experiment:

    1. DINO on unlabelled images. The algorithm builds its own model from its config, so another
       backbone, or another method ("byol", "simclr", "ibot"), is another name.
    2. `export_backbone` takes the teacher's backbone out of the checkpoint.
    3. `weights=` puts it into an ordinary classifier.

Run with:
    python examples/03_pretrain_then_finetune.py
"""
import tempfile

import torch

from optastra import (
    Algorithm, ArrayDataset, Task, Transform, build_dataloader, build_sequential_model, fit, seed_everything,
)
from optastra.backbones import export_backbone
from optastra.training.hooks import WeightDecayScheduleHook

BACKBONE = {"name": "resnet18", "layers": [1, 1, 1, 1], "stem_channels": 16}      # or a ViT
NUM_IMAGES, BATCH_SIZE = 128, 16
STEPS_PER_EPOCH = NUM_IMAGES // BATCH_SIZE

# Two large views for teacher and student, four small ones for the student only. To crop differently, name
# another transform. The first `num_global_views` (2) views have to be the large ones.
VIEWS = [
    {"transforms": [{"name": "random_resized_crop", "size": 32, "scale": (0.4, 1.0)}, "random_hflip"], "count": 2},
    {"transforms": [{"name": "random_resized_crop", "size": 16, "scale": (0.1, 0.4)}, "random_hflip"], "count": 4},
]


def toy_images() -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth blobs; the class is the size of the blobs."""
    g = torch.Generator().manual_seed(0)
    labels = torch.arange(NUM_IMAGES) % 2
    images = [torch.nn.functional.interpolate(torch.randn(1, 3, s, s, generator=g), size=40, mode="bicubic")
              for s in (4 + 8 * labels).tolist()]
    return torch.cat(images), labels


def pretrain(images: torch.Tensor, output_dir: str) -> str:
    algo = Algorithm.create(
        "dino", backbone=BACKBONE,
        head={"hidden_dim": 64, "bottleneck_dim": 32, "num_prototypes": 128},       # the default is the paper's 65536
        # In steps. The defaults assume ImageNet's 1250 steps per epoch, so always set them.
        freeze_prototypes_steps=STEPS_PER_EPOCH, teacher_temp_warmup_steps=2 * STEPS_PER_EPOCH,
    )
    views = Transform.create("multi_view", views=VIEWS)
    loader = build_dataloader(ArrayDataset(images, transform=views), algo, batch_size=BATCH_SIZE, shuffle=True)
    run = fit(algo.build_model(), algo, loader, output_dir=output_dir, epochs=3, device="cpu", clip_grad_norm=3.0,
              optimizer={"name": "adamw", "lr": 1e-3, "weight_decay": 0.04},
              scheduler={"name": "warmup_cosine", "warmup_steps": STEPS_PER_EPOCH},
              hooks=[WeightDecayScheduleHook(0.04, 0.4)])
    # Collapse shows as a teacher entropy near 1, or a marginal entropy near 0.
    print("[pretrain]", {k: round(v, 3) for k, v in run.evaluate(loader).items()})
    return run.checkpointer.latest()


def finetune(images: torch.Tensor, labels: torch.Tensor, weights: str | None, output_dir: str) -> dict:
    seed_everything(1)
    task = Task.create("classification_task")
    model = build_sequential_model({**BACKBONE, "weights": weights}, "global_avg_pool",
                                   {"name": "vanilla_classification_head", "num_classes": 2})
    loader = build_dataloader(ArrayDataset(images, {"labels": labels}), task, batch_size=BATCH_SIZE, shuffle=True)
    run = fit(model, task, loader, output_dir=output_dir, epochs=2, device="cpu",
              optimizer={"name": "adamw", "lr": 1e-3, "lr_multipliers": {"backbone": 0.1}})
    return run.evaluate(loader)


def main() -> None:
    seed_everything(0)
    images, labels = toy_images()
    with tempfile.TemporaryDirectory(prefix="optastra_ssl_") as root:
        checkpoint = pretrain(images, f"{root}/dino")
        weights = export_backbone(checkpoint, f"{root}/backbone.pt")
        print(f"[export] {len(weights)} tensors of the teacher's backbone")
        print("[finetune]", {k: round(v, 3) for k, v in finetune(images, labels, f"{root}/backbone.pt", f"{root}/tuned").items()})


if __name__ == "__main__":
    main()
