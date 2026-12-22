"""Values and error messages of small building blocks that no model preset exercises."""
import math

import pytest
import torch
import torch.nn as nn

from optastra.nn.blocks._pytorch_primitives import (
    get_activation, get_dropout, get_norm, list_activations, list_dropouts, list_norms,
)
from optastra.nn.blocks.geometry.boxes import flatten_anchor_predictions, generate_anchors
from optastra.nn.blocks.readout.pooling import TokenPooling
from optastra.nn.blocks.transformer.attention import MultiHeadSelfAttention
from optastra.nn.blocks.transformer.detr_layers import ConditionalCrossAttention
from optastra.nn.blocks.transformer.patch_embed import PatchEmbedding
from optastra.nn.blocks.transformer.pos_embed import RotaryPosEmbed2D, get_2d_sincos_pos_embed


def test_every_listed_primitive_can_be_built():
    assert all(isinstance(get_norm(n, 8), nn.Module) for n in list_norms())
    assert all(isinstance(get_activation(n), nn.Module) for n in list_activations())
    assert all(isinstance(get_dropout(n, 0.3), nn.Module) for n in list_dropouts())
    assert isinstance(get_norm(None, 8), nn.Identity) and isinstance(get_dropout(None), nn.Identity)
    assert get_dropout("dropout", 0.3).p == 0.3
    assert get_norm("groupnorm", 48).num_groups == 16       # the largest divisor shared with 32


@pytest.mark.parametrize("build", [
    lambda: get_norm("nope", 8), lambda: get_activation("nope"), lambda: get_dropout("nope"),
    lambda: get_norm("groupnorm", 8, num_groups=3), lambda: TokenPooling("nope")(torch.zeros(1, 2, 3)),
    lambda: MultiHeadSelfAttention(10, num_heads=3), lambda: PatchEmbedding(img_size=30, patch_size=16),
    lambda: get_2d_sincos_pos_embed(6, 2), lambda: RotaryPosEmbed2D(6, 2),
    lambda: generate_anchors(1, 1, 8, (), (1.0,), "cpu"), lambda: generate_anchors(1, 1, 8, (1.0,), (), "cpu"),
    lambda: flatten_anchor_predictions(torch.zeros(1, 6, 1, 1), 4),
])
def test_invalid_arguments_raise(build):
    with pytest.raises(ValueError):
        build()


def test_old_layernorm2d_import_path_is_the_same_class():
    from optastra.nn.blocks.convolution.layernorm2d import LayerNorm2d as old
    from optastra.nn.layers.layernorm2d import LayerNorm2d as new
    assert old is new


def test_sincos_embedding_values():
    table = get_2d_sincos_pos_embed(8, (2, 3), cls_token=True)
    assert table.shape == (1, 7, 8) and torch.equal(table[0, 0], torch.zeros(8))
    row, col = 1, 2
    axis = lambda p: [math.sin(p), math.sin(p / 100), math.cos(p), math.cos(p / 100)]
    assert table[0, 1 + row * 3 + col].tolist() == pytest.approx(axis(row) + axis(col), abs=1e-6)
    assert torch.equal(get_2d_sincos_pos_embed(8, (2, 3), cls_token=False), table[:, 1:])


def test_conditional_cross_attention_treats_bool_and_additive_masks_alike():
    torch.manual_seed(0)
    layer = ConditionalCrossAttention(8, 2, dropout=0.0, first_layer=True)
    tgt, memory, pos = torch.randn(1, 3, 8), torch.randn(1, 5, 8), torch.randn(1, 5, 8)
    visible = torch.tensor([True, True, False, True, False]).expand(1, 1, 3, 5)
    additive = torch.zeros(1, 1, 3, 5, dtype=torch.float64).masked_fill(~visible, float("-inf"))
    call = lambda mask, mem=memory: layer(tgt, mem, None, pos, torch.zeros(1, 3, 8), mask)
    torch.testing.assert_close(call(visible), call(additive))
    changed = memory.clone()
    changed[:, [2, 4]] += 10.0      # hidden tokens have no influence
    torch.testing.assert_close(call(visible), call(visible, changed))
