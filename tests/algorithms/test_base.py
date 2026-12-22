import pytest

from optastra.algorithms import Algorithm, SimCLRTask
from optastra.algorithms.base import Algorithm as Base


class _Minimal(Base):
    forward_model = compute_losses = reduce_losses = lambda self, *a: None


def test_defaults_of_a_minimal_algorithm():
    algo = _Minimal()
    with pytest.raises(NotImplementedError, match="_Minimal"):
        algo.build_model()
    assert algo.state_dict() == {} and algo.load_state_dict({}) is None and algo.compute_metrics(None, None) == {}
    [hook] = algo.hooks()
    hook.after_step(None)           # stateless: nothing to update
    assert hook.state_dict() == {}


def test_batches_need_enough_views():
    with pytest.raises(ValueError, match="'views'"):
        _Minimal().validate_batch({"inputs": 0})
    with pytest.raises(ValueError, match=">= 2 views"):
        _Minimal().validate_batch({"views": [0]})


def test_output_checks():
    with pytest.raises(ValueError, match="per-view embeddings"):
        SimCLRTask().validate_predictions([0])
    with pytest.raises(ValueError, match="student_logits"):
        Algorithm.create("dino").validate_predictions({})


@pytest.mark.parametrize("overrides, message", [
    ({"num_global_views": 0}, "num_global_views"),
    ({"teacher_targets": "nope"}, "teacher_targets"),
])
def test_dino_config_checks(overrides, message):
    with pytest.raises(ValueError, match=message):
        Algorithm.create("dino", **overrides)
