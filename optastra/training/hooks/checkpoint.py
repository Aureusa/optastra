import logging

from .base import Hook
from .best_metric import BestMetricTracker, resolve_tracker
from ..checkpointer import Checkpointer
from ..state import TrainerState


class CheckpointHook(Hook):
    """
    Saves a resumable checkpoint after every `save_every` optimizer steps and
    after the last one (0 = never). `ckpt_<N>.pt` holds exactly N steps, so with
    `save_every` = batches per epoch, resuming starts at an epoch boundary.
    `keep_last` deletes all but the newest N of them (None keeps all).
    File naming and format are owned by the Checkpointer.
    """
    main_process_only = True  # writes files / prints: rank 0 only in multi-process runs
    priority = 100  # after SchedulerHook/EvalHook/etc., so their state for this iter is saved

    def __init__(self, checkpointer: Checkpointer | str, save_every: int = 500, keep_last: int | None = None):
        if keep_last is not None and keep_last < 1:
            raise ValueError(f"keep_last must be at least 1, or None to keep all checkpoints, got {keep_last}.")
        self.checkpointer = Checkpointer.resolve(checkpointer)
        self.save_every = save_every
        self.keep_last = keep_last
        self._saved_step = 0

    def before_train(self, state: TrainerState) -> None:
        self._saved_step = state.start_iter     # a resumed run needs no new file until it has trained

    def after_step(self, state: TrainerState) -> None:
        if self.save_every > 0 and state.step % self.save_every == 0:
            self._save(state)

    def after_train(self, state: TrainerState) -> None:
        if self.save_every > 0 and state.step != self._saved_step:
            self._save(state)

    def _save(self, state: TrainerState) -> None:
        self.checkpointer.save(state, self.checkpointer.periodic_name(state.step))
        self._saved_step = state.step
        if self.keep_last is not None:
            self.checkpointer.prune(self.keep_last)


class BestCheckpointHook(Hook):
    """
    Saves a checkpoint whenever the tracked metric improves on an eval,
    overwriting the previous best. Add one per metric you want a "best"
    model for; pass the same `tracker` as EarlyStoppingHook to have both
    agree on what "best" means.
    """
    # Runs on every process, so that all of them know the best value; only rank 0 writes the file.
    priority = 100  # after EarlyStoppingHook etc. have updated for this eval

    def __init__(
            self,
            checkpointer: Checkpointer | str,
            metric: str | None = None,
            mode: str | None = None,
            tracker: BestMetricTracker | None = None,
            filename: str | None = None,
        ):
        self.checkpointer = Checkpointer.resolve(checkpointer)
        self.tracker = resolve_tracker(tracker, metric, mode)
        self.filename = filename or self.checkpointer.best_name(self.tracker.metric)
        self.logger = logging.getLogger("optastra.train")

    def after_eval(self, state: TrainerState) -> None:
        if not self.tracker.update(state):
            return
        path = self.checkpointer.save(
            state, self.filename,
            extra={"metric": self.tracker.metric, "value": self.tracker.best},
        )
        self.logger.info(
            f"New best {self.tracker.metric}={self.tracker.best:.4f} at iter {state.iter}, saved to {path}"
        )

    def state_dict(self) -> dict:
        return {"tracker": self.tracker.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        if "tracker" in state:
            self.tracker.load_state_dict(state["tracker"])
