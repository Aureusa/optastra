from __future__ import annotations

import math

import torch
from torchvision.ops import batched_nms as tv_batched_nms
from torchvision.ops import box_iou


def _centers_and_sizes(boxes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    widths = (x2 - x1).clamp(min=1e-6)
    heights = (y2 - y1).clamp(min=1e-6)
    ctr_x = x1 + 0.5 * widths
    ctr_y = y1 + 0.5 * heights
    return ctr_x, ctr_y, widths, heights


def generate_anchors(
    height: int,
    width: int,
    stride: int,
    scales: tuple[float, ...],
    aspect_ratios: tuple[float, ...],
    device: torch.device,
) -> torch.Tensor:
    """Generate XYXY anchors for one FPN level."""
    if not scales:
        raise ValueError("'scales' must not be empty.")
    if not aspect_ratios:
        raise ValueError("'aspect_ratios' must not be empty.")

    base_anchors = []
    for scale in scales:
        for ratio in aspect_ratios:
            area = (stride * scale) ** 2
            w = math.sqrt(area / ratio)
            h = ratio * w
            base_anchors.append(torch.tensor([-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h], device=device))
    base_anchors = torch.stack(base_anchors, dim=0)  # (A, 4)

    shifts_x = (torch.arange(width, device=device, dtype=torch.float32) + 0.5) * stride
    shifts_y = (torch.arange(height, device=device, dtype=torch.float32) + 0.5) * stride
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    shifts = torch.stack((shift_x, shift_y, shift_x, shift_y), dim=-1).reshape(-1, 4)  # (H*W, 4)

    # Location-major order: all A anchors of cell (0, 0), then all A anchors of cell (0, 1), ...
    anchors = base_anchors[None, :, :] + shifts[:, None, :]
    return anchors.reshape(-1, 4)


def flatten_anchor_predictions(pred: torch.Tensor, values_per_anchor: int) -> torch.Tensor:
    """Reorder a dense per-anchor prediction map so row ``i`` belongs to anchor ``i``.

    A conv head predicts ``(N, A * K, H, W)`` with channels grouped anchor-major
    (the K values of anchor 0, then anchor 1, ...). :func:`generate_anchors`
    enumerates anchors location-major (all A anchors of one cell, then the next
    cell). A plain ``reshape(-1)`` of the head output would pair the score of
    anchor ``a`` at cell ``(y, x)`` with a different anchor, so every consumer of
    RPN-style outputs must go through this function.

    :param pred: Tensor of shape (N, A * K, H, W).
    :param values_per_anchor: K -- 1 for objectness logits, 4 for box deltas.
    :return: Tensor of shape (N, H * W * A, K), in the same order as generate_anchors().
    """
    n, c, h, w = pred.shape
    if c % values_per_anchor != 0:
        raise ValueError(f"Channel count {c} is not divisible by values_per_anchor={values_per_anchor}.")
    num_anchors = c // values_per_anchor
    pred = pred.view(n, num_anchors, values_per_anchor, h, w)
    return pred.permute(0, 3, 4, 1, 2).reshape(n, h * w * num_anchors, values_per_anchor)


def encode_boxes(
    anchors: torch.Tensor,
    target_boxes: torch.Tensor,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
) -> torch.Tensor:
    """Encode target boxes as deltas relative to anchors."""
    wx, wy, ww, wh = weights
    ax, ay, aw, ah = _centers_and_sizes(anchors)
    tx, ty, tw, th = _centers_and_sizes(target_boxes)

    dx = wx * (tx - ax) / aw
    dy = wy * (ty - ay) / ah
    dw = ww * torch.log(tw / aw)
    dh = wh * torch.log(th / ah)
    return torch.stack((dx, dy, dw, dh), dim=-1)


def apply_deltas_to_anchors(
    deltas: torch.Tensor,
    anchors: torch.Tensor,
    weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    scale_clamp: float = math.log(1000.0 / 16.0),
) -> torch.Tensor:
    """Decode predicted deltas back to XYXY boxes."""
    wx, wy, ww, wh = weights
    ax, ay, aw, ah = _centers_and_sizes(anchors)

    dx = deltas[..., 0] / wx
    dy = deltas[..., 1] / wy
    dw = (deltas[..., 2] / ww).clamp(max=scale_clamp)
    dh = (deltas[..., 3] / wh).clamp(max=scale_clamp)

    pred_cx = dx * aw + ax
    pred_cy = dy * ah + ay
    pred_w = torch.exp(dw) * aw
    pred_h = torch.exp(dh) * ah

    x1 = pred_cx - 0.5 * pred_w
    y1 = pred_cy - 0.5 * pred_h
    x2 = pred_cx + 0.5 * pred_w
    y2 = pred_cy + 0.5 * pred_h
    return torch.stack((x1, y1, x2, y2), dim=-1)


def pairwise_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    return box_iou(boxes1, boxes2)


def clip_boxes_to_image(boxes: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    height, width = image_size
    x_coords = boxes[..., 0::2].clamp(min=0.0, max=float(width))
    y_coords = boxes[..., 1::2].clamp(min=0.0, max=float(height))
    return torch.stack((x_coords[..., 0], y_coords[..., 0], x_coords[..., 1], y_coords[..., 1]), dim=-1)


def remove_small_boxes(boxes: torch.Tensor, min_size: float) -> torch.Tensor:
    ws = boxes[:, 2] - boxes[:, 0]
    hs = boxes[:, 3] - boxes[:, 1]
    return torch.where((ws >= min_size) & (hs >= min_size))[0]


def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, level_ids: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), dtype=torch.long, device=boxes.device)
    return tv_batched_nms(boxes, scores, level_ids, iou_threshold)

def flip_boxes(boxes: torch.Tensor, image_width: int, image_height: int = None, f_type: str = "h") -> torch.Tensor:
    """
    Flip boxes either horizontally or vertically.
    
    :param boxes: Tensor of shape (N, 4) containing boxes in XYXY format.
    :param image_width: Width of the image for horizontal flip.
    :param image_height: Height of the image for vertical flip.
    :param f_type: Type of flip, either 'h' for horizontal or 'v' for vertical.
    :return: Tensor of shape (N, 4) containing flipped boxes
    """
    x1, y1, x2, y2 = boxes.unbind(dim=-1)

    if f_type == "v":
        if image_height is None:
            raise ValueError("image_height must be specified for vertical flip")
        flipped_y1 = image_height - y2
        flipped_y2 = image_height - y1
        return torch.stack((x1, flipped_y1, x2, flipped_y2), dim=-1)
    elif f_type == "h":
        flipped_x1 = image_width - x2
        flipped_x2 = image_width - x1
        return torch.stack((flipped_x1, y1, flipped_x2, y2), dim=-1)
    raise ValueError(f"f_type must be 'h' or 'v', got {f_type!r}.")
