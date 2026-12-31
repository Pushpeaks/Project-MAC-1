"""Unit tests for visual diffing, contour merging, cropping, and deterministic IDs."""

from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover - optional when verifying syntax before pip install
    cv2 = None

from src.diff_engine import BoundingBox, compute_content_hash, compute_iou, merge_nearby_boxes
from src.vector_sync import deterministic_point_id


def test_deterministic_point_id_is_stable_and_normalized() -> None:
    id_a = deterministic_point_id("deck\\slide_01.png", "r_32_64_128_64")
    id_b = deterministic_point_id("deck/slide_01.png", "r_32_64_128_64")
    id_c = deterministic_point_id("deck/slide_01.png", "r_32_200_128_64")

    assert id_a == id_b
    assert id_a != id_c


def test_merge_nearby_boxes_combines_words_into_paragraph_box() -> None:
    word_boxes = [
        BoundingBox(x=100, y=200, w=50, h=20),
        BoundingBox(x=160, y=200, w=60, h=20),
        BoundingBox(x=105, y=230, w=110, h=20),
        # Far away separate box
        BoundingBox(x=600, y=500, w=100, h=30),
    ]
    merged = merge_nearby_boxes(word_boxes, pad_x=20, pad_y=15)

    assert len(merged) == 2
    assert merged[0] == BoundingBox(x=100, y=200, w=120, h=50)
    assert merged[1] == BoundingBox(x=600, y=500, w=100, h=30)


def test_bounding_box_padding_clamps_to_image_bounds() -> None:
    box = BoundingBox(x=4, y=6, w=50, h=40)
    padded = box.padded(pad=12, image_width=100, image_height=80)
    assert padded == BoundingBox(x=0, y=0, w=66, h=58)


def test_compute_iou() -> None:
    a = BoundingBox(x=0, y=0, w=100, h=100)
    b = BoundingBox(x=50, y=0, w=100, h=100)
    c = BoundingBox(x=200, y=200, w=50, h=50)

    assert abs(compute_iou(a, b) - (5000 / 15000)) < 1e-6
    assert compute_iou(a, c) == 0.0


def test_content_hash_ignores_surrounding_whitespace() -> None:
    assert compute_content_hash("Hello world") == compute_content_hash("  Hello world \n")


def test_ssim_diff_engine_end_to_end() -> None:
    if cv2 is None:
        return
    from src.diff_engine import compute_ssim_diff, crop_regions

    base = np.full((360, 640, 3), 245, dtype=np.uint8)
    cv2.putText(base, "Quarterly Revenue Report", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(base, "Target: 120ms latency", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    # Identical image -> unchanged
    same_result = compute_ssim_diff(base, base.copy())
    assert same_result.status == "unchanged"
    assert same_result.boxes == []

    # Single-region edit -> changed with 1 merged bounding box in lower half
    edited = np.full((360, 640, 3), 245, dtype=np.uint8)
    cv2.putText(edited, "Quarterly Revenue Report", (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)
    cv2.putText(edited, "Target: 45ms latency", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

    diff_result = compute_ssim_diff(base, edited, ssim_threshold=0.995)
    assert diff_result.status == "changed"
    assert len(diff_result.boxes) == 1
    assert diff_result.boxes[0].y > 200

    crops = crop_regions(edited, diff_result.boxes, padding=12)
    assert len(crops) == 1
    assert crops[0][1].shape[0] > 0 and crops[0][1].shape[1] > 0

    # Dimension shift should not raise
    resized = cv2.resize(edited, (650, 366))
    resized_result = compute_ssim_diff(base, resized, ssim_threshold=0.995)
    assert resized_result.image_width == 650
    assert resized_result.image_height == 366
