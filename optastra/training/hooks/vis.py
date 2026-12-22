import os

import numpy as np

from .base import Hook
from ..state import TrainerState


class VisualizerHook(Hook):
    """Every `visualize_every` iterations, saves the first image of the batch
    (of the first view, for multi-view batches) before and after the batch
    transforms. Register it before BatchTransformHook, or the "before" panel
    already shows the transformed image.

    Images with 1, 3 or 4 channels are drawn as they are; of any other channel
    count the first three (or the first) are shown. matplotlib is imported
    lazily on first use, so `import optastra` never pulls it in."""
    main_process_only = True  # writes files / prints: rank 0 only in multi-process runs

    def __init__(self, output_dir: str, visualize_every: int = 500):
        self.output_dir = output_dir
        self.visualize_every = visualize_every
        self.vis = None
        os.makedirs(output_dir, exist_ok=True)

    def _is_due(self, state: TrainerState) -> bool:
        return self.visualize_every > 0 and state.iter > 0 and state.iter % self.visualize_every == 0

    @staticmethod
    def _first_image(state: TrainerState) -> np.ndarray:
        """(H, W, C) array matplotlib can draw."""
        batch = state.current_batch
        images = batch["inputs"] if "inputs" in batch else batch["views"][0]
        image = images[0].detach().float().cpu()
        if image.shape[0] not in (1, 3, 4):
            image = image[:3] if image.shape[0] > 4 else image[:1]
        return image.permute(1, 2, 0).numpy()

    def before_step(self, state: TrainerState) -> None:
        if not self._is_due(state):
            return
        if self.vis is None:
            from ...visualization.visualizer import Visualizer  # lazy: imports matplotlib
            self.vis = Visualizer(nrows=1, ncols=2, figsize=(10, 5))
        self.vis.draw_image(self._first_image(state), title=f"Pre Transform (it={state.iter})", row=0, col=0)

    def after_step(self, state: TrainerState) -> None:
        if not self._is_due(state):
            return
        self.vis.draw_image(self._first_image(state), title=f"Post Transform (it={state.iter})", row=0, col=1)
        self.vis.save(os.path.join(self.output_dir, f"visualization_iter_{state.iter}.png"))
