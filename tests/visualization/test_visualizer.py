import warnings

import numpy as np
import pytest

pytest.importorskip("matplotlib").use("Agg")
from optastra.visualization.visualizer import Visualizer   # noqa: E402


def test_draw_image_replaces_the_cell_and_save_writes_a_file(tmp_path):
    vis = Visualizer(nrows=1, ncols=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # quiet on a machine without a display
        vis.draw_image(np.zeros((4, 4)), row=0, col=1)
        vis.draw_image(np.ones((2, 3)), cmap="gray", title="t", xlabel="x", ylabel="y", row=0, col=1)
    ax = vis.ax[0, 1]
    assert (ax.get_title(), ax.get_xlabel(), ax.get_ylabel()) == ("t", "x", "y")
    assert len(ax.images) == 1 and ax.images[0].get_array().shape == (2, 3)
    assert not vis.ax[0, 0].images
    vis.save(tmp_path / "out.png")
    assert (tmp_path / "out.png").stat().st_size > 0


def test_single_cell_and_out_of_range_cells():
    vis = Visualizer()
    assert vis.ax.shape == (1, 1)
    with pytest.raises(ValueError, match="out of bounds"):
        vis.draw_image(np.zeros((2, 2)), row=1)
