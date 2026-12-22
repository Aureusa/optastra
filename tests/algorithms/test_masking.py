import numpy as np
import pytest
import torch

from optastra import Algorithm, PatchMasker
from optastra.algorithms import PatchMaskConfig

NAMES = ["random_patch_mask", "block_patch_mask"]


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("grid", [(14, 14), (4, 9), (1, 5)])
def test_exact_count_of_masked_patches(name, grid):
    torch.manual_seed(0)
    n = grid[0] * grid[1]
    masks = PatchMasker.create(name, ratio=(0.4, 0.4), probability=1.0)(20, grid)
    assert masks.dtype == torch.bool and masks.shape == (20, n)
    assert (masks.sum(dim=1) == int(0.4 * n)).all()
    assert len({tuple(m.tolist()) for m in masks}) > 1


@pytest.mark.parametrize("name", NAMES)
def test_probability_and_ratio_range(name):
    torch.manual_seed(0)
    counts = PatchMasker.create(name, ratio=(0.2, 0.6), probability=0.5)(1000, (10, 10)).sum(dim=1)
    masked = counts[counts > 0]
    assert 0.45 < len(masked) / 1000 < 0.55
    assert masked.min() >= 20 and masked.max() <= 60
    assert 37 < masked.float().mean() < 42
    assert PatchMasker.create(name, probability=0.0)(8, (10, 10)).sum() == 0
    assert PatchMasker.create(name, ratio=(1.0, 1.0), probability=1.0)(2, (10, 10)).all()


def test_block_masks_are_more_contiguous_than_random_ones():
    def neighbour_pairs(name):
        torch.manual_seed(0)
        m = PatchMasker.create(name, ratio=(0.3, 0.3), probability=1.0)(50, (14, 14)).view(50, 14, 14)
        return ((m[:, 1:] & m[:, :-1]).sum() + (m[:, :, 1:] & m[:, :, :-1]).sum()).item()

    assert neighbour_pairs("block_patch_mask") > 1.5 * neighbour_pairs("random_patch_mask")


@pytest.mark.parametrize("name", NAMES)
def test_masks_follow_the_torch_seed(name):
    masker = PatchMasker.create(name, probability=1.0)
    torch.manual_seed(3)
    first, second = masker(4, (8, 8)), masker(4, (8, 8))
    torch.manual_seed(3)
    assert torch.equal(masker(4, (8, 8)), first)
    assert not torch.equal(first, second)


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError, match="ratio"):
        PatchMaskConfig(ratio=(0.5, 0.1))
    with pytest.raises(ValueError, match="probability"):
        PatchMasker.create("random_patch_mask", probability=2.0)


def test_a_custom_masker_plugs_in_by_name():
    class FirstPatches(PatchMasker):
        def sample_mask(self, grid_size, count, rng):
            return (np.arange(grid_size[0] * grid_size[1]) < count).reshape(grid_size)

    PatchMasker.register(FirstPatches, config=PatchMaskConfig(ratio=(0.25, 0.25), probability=1.0), name="unit_test_first")
    algo = Algorithm.create("ibot", backbone=("vit_tiny", {"img_size": 32, "patch_size": 8, "depth": 1}),
                            head={"hidden_dim": 8, "num_prototypes": 8}, masker="unit_test_first")
    masks = algo.build_model()._sample_masks(torch.zeros(3, 3, 32, 32))
    assert torch.equal(masks, (torch.arange(16) < 4).expand(3, 16))
