import pytest
import torch

from optastra.data.sample import Sample
from optastra.transforms import MultiViewTransform, Transform, ViewGroup, rng
from optastra.transforms import functional as FN
from optastra.transforms.pixmix import PixMix, PixMixConfig


def test_sharpness_leaves_images_without_interior_unchanged():
    image = torch.rand(3, 2, 8)
    assert FN.adjust_sharpness(image, 3.0) is image


def test_sampling_more_elements_than_there_are():
    assert sorted(rng.sample("abc", 3)) == ["a", "b", "c"]
    with pytest.raises(ValueError, match="Cannot sample 4"):
        rng.sample("abc", 4)


def test_multiview_needs_a_pipeline_and_one_way_of_counting():
    flip = Transform.create("random_hflip")
    with pytest.raises(ValueError, match="at least one"):
        MultiViewTransform([])
    with pytest.raises(ValueError, match="not both"):
        MultiViewTransform(ViewGroup(flip, 2), n_views=2)


@pytest.mark.parametrize("mixer", [
    torch.full((1, 8, 8), 255, dtype=torch.uint8),          # one channel, another size, integer
    Sample(image=torch.ones(4, 6, 6)),
])
def test_pixmix_mixing_images_are_fitted_to_the_input(mixer):
    out = PixMix(PixMixConfig(), mixing_set=[mixer])._get_mixing_image(torch.zeros(4, 6, 6))
    assert torch.equal(out, torch.ones(4, 6, 6))


def test_pixmix_rejects_mixing_images_with_other_channels():
    with pytest.raises(ValueError, match="2 channels, input has 4"):
        PixMix(PixMixConfig(), mixing_set=[torch.ones(2, 6, 6)])._get_mixing_image(torch.zeros(4, 6, 6))
