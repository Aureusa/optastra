"""A complete training run: data, augmentation, model, task, and `fit` -- which
adds the optimizer, LR schedule, evaluation, best / periodic checkpoints,
early stopping, logs and resuming. Toy-sized, with synthetic data, so it runs
on a CPU in a few seconds; a real script has the same shape.

`fit` only puts existing parts together. To wire a `Trainer` and hooks
yourself, see examples 11 (custom hooks, resuming) and 13 (multi-GPU).

Run with:
    python examples/05_full_training_pipeline.py
"""
import os
import shutil
import tempfile

import torch

from optastra import (
    ArrayDataset, Task, build_dataloader, build_sequential_model, count_parameters, fit, load_run, seed_everything,
)

NUM_CLASSES = 3
CLASS_COLOURS = 0.9 + 0.1 * torch.eye(3)


def toy_images(num_samples: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """uint8 noise images whose dominant colour is the class."""
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, NUM_CLASSES, (num_samples,), generator=g)
    images = torch.randint(0, 256, (num_samples, 3, 32, 32), generator=g) * CLASS_COLOURS[labels][:, :, None, None]
    return images.to(torch.uint8), labels


def main() -> None:
    output_dir = tempfile.mkdtemp(prefix="optastra_run_")
    seed_everything(42)

    # TASK -- owns the loss, the metrics, and how batches are collated.
    task = Task.create("classification_task")

    # DATA -- `ArrayDataset` is for arrays in memory. Any Dataset that returns a `Sample` works.
    def loader(num_samples: int, seed: int, transform: list, shuffle: bool = False):
        images, labels = toy_images(num_samples, seed)
        return build_dataloader(ArrayDataset(images, {"labels": labels}, transform), task=task, batch_size=16, shuffle=shuffle)

    train_loader = loader(256, 0, ["to_float", "random_hflip", {"name": "random_rotation", "degrees": (-20.0, 20.0)}], shuffle=True)
    val_loader = loader(64, 1, ["to_float"])
    test_loader = loader(64, 2, ["to_float"])

    # MODEL -- backbone -> neck -> head, each a name or {"name": ..., option: value}.
    model = build_sequential_model("resnet18", "global_avg_pool", {"name": "vanilla_classification_head", "num_classes": NUM_CLASSES})
    print(f"{type(model).__name__} with {count_parameters(model):,} parameters")

    settings = dict(
        output_dir=output_dir,
        epochs=3,
        optimizer={"name": "adamw", "lr": 1e-3, "lr_multipliers": {"backbone": 0.5}},
        scheduler={"name": "warmup_cosine", "warmup_steps": 5},     # ends when the run ends
        patience=3,                 # evaluations (one per epoch by default) without improvement
        log_every=10,
        # Options of the Trainer: how a step is executed.
        device="cpu",
        precision="fp32",           # or "bf16" / "fp16"
        clip_grad_norm=1.0,
    )
    run = fit(model, task, train_loader, val_loader, **settings)
    print(f"best validation loss: {run.best:.4f}")
    print(f"test, with the best weights: { {k: round(v, 4) for k, v in run.evaluate(test_loader).items()} }")
    print(f"in the output directory: {sorted(os.listdir(output_dir))}")

    # Running the script again continues an interrupted run. This one is finished, so nothing is trained ...
    again = fit(model, task, train_loader, val_loader, **settings)
    print(f"second call: started at step {again.trainer.state.start_iter} of {again.trainer.state.max_iter}")

    # ... and changed settings do not silently continue the old run.
    try:
        fit(model, task, train_loader, val_loader, **{**settings, "optimizer": {"name": "adamw", "lr": 1e-5}})
    except FileExistsError as error:
        print(f"refused: {error}")

    # Later, in another script: the trained model from the directory alone.
    trained, _ = load_run(output_dir)
    print(f"load_run: {type(trained).__name__} built from {trained.component_ref.overrides['backbone'].name}")
    shutil.rmtree(output_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
