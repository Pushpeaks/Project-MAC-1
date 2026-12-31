"""OpenCV + SSIM visual diffing engine with noise filtering, shift alignment, and contour merging."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

DiffStatus = Literal["new_file", "unchanged", "changed"]


@dataclass(frozen=True, slots=True)
class BoundingBox:
    """Axis-aligned rectangle in image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int

    @property
    def x2(self) -> int:
        return self.x + self.w

    @property
    def y2(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.w, self.h)

    def as_dict(self) -> dict[str, int]:
        return {"x": self.x, "y": self.y, "w": self.w, "h": self.h}

    def padded(self, pad: int, image_width: int, image_height: int) -> BoundingBox:
        """Return a box expanded by ``pad`` pixels, clamped to image bounds."""
        x1 = max(0, self.x - pad)
        y1 = max(0, self.y - pad)
        x2 = min(image_width, self.x2 + pad)
        y2 = min(image_height, self.y2 + pad)
        return BoundingBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1)

    def region_id(self, grid_size: int = 32) -> str:
        """Return a stable grid-snapped region identifier for deterministic IDs."""
        gx = (self.x // grid_size) * grid_size
        gy = (self.y // grid_size) * grid_size
        gw = max(grid_size, round(self.w / grid_size) * grid_size)
        gh = max(grid_size, round(self.h / grid_size) * grid_size)
        return f"r_{gx}_{gy}_{gw}_{gh}"

    def overlaps(self, other: BoundingBox, pad_x: int = 0, pad_y: int = 0) -> bool:
        """Return True if two boxes overlap after expanding by ``pad_x``/``pad_y``."""
        return not (
            self.x2 + pad_x < other.x
            or other.x2 + pad_x < self.x
            or self.y2 + pad_y < other.y
            or other.y2 + pad_y < self.y
        )

    def union(self, other: BoundingBox) -> BoundingBox:
        """Return the smallest bounding box containing both boxes."""
        x1 = min(self.x, other.x)
        y1 = min(self.y, other.y)
        x2 = max(self.x2, other.x2)
        y2 = max(self.y2, other.y2)
        return BoundingBox(x=x1, y=y1, w=x2 - x1, h=y2 - y1)


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two bounding boxes."""
    ix1 = max(box_a.x, box_b.x)
    iy1 = max(box_a.y, box_b.y)
    ix2 = min(box_a.x2, box_b.x2)
    iy2 = min(box_a.y2, box_b.y2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    union = box_a.area + box_b.area - inter
    return inter / union if union > 0 else 0.0


@dataclass(slots=True)
class DiffResult:
    status: DiffStatus
    ssim_score: float
    diff_score: float
    boxes: list[BoundingBox]
    image_width: int
    image_height: int
    changed_area_ratio: float
    shift_detected: tuple[int, int] = (0, 0)


def compute_content_hash(text: str) -> str:
    """Return a short deterministic SHA-256 hex digest for text content."""
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


def load_image(path: Path) -> np.ndarray:
    """Load an image in BGR format via OpenCV, raising if unreadable."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read image: {path}")
    return image


def _odd_kernel(size: int) -> int:
    if size <= 1:
        return 0
    return size if size % 2 == 1 else size + 1


def align_image_shift(
    old_gray: np.ndarray,
    new_gray: np.ndarray,
    max_shift_px: int = 120,
    min_inliers: int = 18,
) -> tuple[np.ndarray, tuple[int, int]]:
    """Detect and compensate global translation shifts (e.g. +20px vertical shift).

    Uses ORB keypoints + RANSAC partial affine estimation so adding a single
    banner or line at the top does not force re-OCR of the entire lower slide.
    """
    try:
        orb = cv2.ORB_create(nfeatures=800)
        kp1, des1 = orb.detectAndCompute(old_gray, None)
        kp2, des2 = orb.detectAndCompute(new_gray, None)
        if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
            return old_gray, (0, 0)

        matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = matcher.match(des1, des2)
        if len(matches) < min_inliers:
            return old_gray, (0, 0)

        matches = sorted(matches, key=lambda m: m.distance)[:200]
        pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
        pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

        deltas = pts2 - pts1
        med_dx = float(np.median(deltas[:, 0]))
        med_dy = float(np.median(deltas[:, 1]))

        # Skip alignment if there is essentially no shift.
        if abs(med_dx) < 2.0 and abs(med_dy) < 2.0:
            return old_gray, (0, 0)
        if abs(med_dx) > max_shift_px or abs(med_dy) > max_shift_px:
            return old_gray, (0, 0)

        # Require a strong consensus of keypoints agreeing on the same shift.
        dists = np.hypot(deltas[:, 0] - med_dx, deltas[:, 1] - med_dy)
        inliers = int(np.sum(dists <= 4.0))
        if inliers < min_inliers or (inliers / len(matches)) < 0.45:
            return old_gray, (0, 0)

        h, w = new_gray.shape[:2]
        tx = int(round(med_dx))
        ty = int(round(med_dy))
        matrix = np.float32([[1, 0, tx], [0, 1, ty]])
        aligned = cv2.warpAffine(
            old_gray,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned, (tx, ty)
    except cv2.error:
        return old_gray, (0, 0)


def merge_nearby_boxes(
    boxes: list[BoundingBox],
    pad_x: int = 28,
    pad_y: int = 18,
) -> list[BoundingBox]:
    """Iteratively merge nearby bounding boxes into clean paragraph/region boxes."""
    if len(boxes) <= 1:
        return list(boxes)

    merged = list(boxes)
    changed = True
    while changed:
        changed = False
        next_pass: list[BoundingBox] = []
        used = [False] * len(merged)

        for i in range(len(merged)):
            if used[i]:
                continue
            current = merged[i]
            used[i] = True
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                if current.overlaps(merged[j], pad_x=pad_x, pad_y=pad_y):
                    current = current.union(merged[j])
                    used[j] = True
                    changed = True
            next_pass.append(current)

        merged = next_pass

    merged.sort(key=lambda b: (b.y, b.x))
    return merged


def detect_layout_regions(
    image_bgr: np.ndarray,
    dilate_x: int = 42,
    dilate_y: int = 18,
    min_area: int = 2500,
) -> list[BoundingBox]:
    """Detect initial paragraph/block regions on a slide using OpenCV morphology.

    Used during first-time ingestion so a brand-new slide is indexed as clean
    layout-aware region chunks instead of a single full-page blob.
    """
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Adaptive gradient / edge-based text mask handles both light and dark headers.
    grad_x = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=3)
    mag = cv2.convertScaleAbs(cv2.addWeighted(cv2.convertScaleAbs(grad_x), 0.7, cv2.convertScaleAbs(grad_y), 0.3, 0))
    _, binary = cv2.threshold(mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Suppress very long full-width divider lines/borders before dilating words.
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 4), 1))
    horiz_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_k)
    binary = cv2.subtract(binary, horiz_lines)

    # Connect letters -> words -> lines -> paragraph blocks.
    k_w = max(9, min(dilate_x, w // 12))
    k_h = max(5, min(dilate_y, h // 18))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, k_h))
    grouped = cv2.dilate(binary, kernel, iterations=1)

    contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BoundingBox] = []
    max_area = int(w * h * 0.85)
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        area = bw * bh
        if area < min_area or area > max_area:
            continue
        if bw < 24 or bh < 14:
            continue
        boxes.append(BoundingBox(x=x, y=y, w=bw, h=bh))

    if not boxes:
        return [BoundingBox(x=0, y=0, w=w, h=h)]

    merged = merge_nearby_boxes(boxes, pad_x=10, pad_y=6)
    return merged or [BoundingBox(x=0, y=0, w=w, h=h)]


def compute_ssim_diff(
    old_image: np.ndarray,
    new_image: np.ndarray,
    ssim_threshold: float = 0.999,
    diff_binary_threshold: int = 35,
    min_contour_area: int = 120,
    merge_padding_x: int = 28,
    merge_padding_y: int = 18,
    gaussian_blur_kernel: int = 5,
    morph_open_kernel: int = 3,
    enable_shift_alignment: bool = True,
) -> DiffResult:
    """Compare two BGR images via SSIM and return merged changed bounding boxes."""
    new_h, new_w = new_image.shape[:2]
    old_gray = cv2.cvtColor(old_image, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(new_image, cv2.COLOR_BGR2GRAY)

    # Align dimensions if the image shifted slightly during export/save.
    if old_gray.shape != new_gray.shape:
        old_gray = cv2.resize(old_gray, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Optional shift-tolerant alignment (ORB + consensus translation).
    shift_detected = (0, 0)
    if enable_shift_alignment:
        old_gray, shift_detected = align_image_shift(old_gray, new_gray)

    # Optional Gaussian blur pre-pass suppresses JPEG ringing & chroma noise
    # while keeping genuine text/shape edits clearly visible in SSIM.
    blur_k = _odd_kernel(gaussian_blur_kernel)
    cmp_old = cv2.GaussianBlur(old_gray, (blur_k, blur_k), 0) if blur_k >= 3 else old_gray
    cmp_new = cv2.GaussianBlur(new_gray, (blur_k, blur_k), 0) if blur_k >= 3 else new_gray

    # Handle very small images safely (SSIM default window is 7x7).
    min_dim = min(new_h, new_w)
    win_size = min(7, min_dim if min_dim % 2 == 1 else max(1, min_dim - 1))
    if win_size < 3:
        diff_score = float(np.mean(np.abs(cmp_old.astype(np.float32) - cmp_new.astype(np.float32))) / 255.0)
        score = 1.0 - diff_score
        if score >= ssim_threshold:
            return DiffResult("unchanged", score, diff_score, [], new_w, new_h, 0.0, shift_detected)
        full = BoundingBox(0, 0, new_w, new_h)
        return DiffResult("changed", score, diff_score, [full], new_w, new_h, 1.0, shift_detected)

    score, diff_map = ssim(cmp_old, cmp_new, full=True, win_size=win_size)
    score = float(score)
    diff_score = max(0.0, 1.0 - score)

    if score >= ssim_threshold:
        return DiffResult(
            status="unchanged",
            ssim_score=score,
            diff_score=diff_score,
            boxes=[],
            image_width=new_w,
            image_height=new_h,
            changed_area_ratio=0.0,
            shift_detected=shift_detected,
        )

    diff_uint8 = np.clip((1.0 - diff_map) * 255.0, 0, 255).astype(np.uint8)
    _, thresh = cv2.threshold(diff_uint8, diff_binary_threshold, 255, cv2.THRESH_BINARY)

    # Adaptive morphological opening removes 1-2px ringing specks from JPEG saves.
    open_k = _odd_kernel(morph_open_kernel)
    if open_k >= 3:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_boxes: list[BoundingBox] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h >= min_contour_area:
            raw_boxes.append(BoundingBox(x=x, y=y, w=w, h=h))

    merged_boxes = merge_nearby_boxes(raw_boxes, pad_x=merge_padding_x, pad_y=merge_padding_y)

    if not merged_boxes:
        return DiffResult(
            status="unchanged",
            ssim_score=score,
            diff_score=diff_score,
            boxes=[],
            image_width=new_w,
            image_height=new_h,
            changed_area_ratio=0.0,
            shift_detected=shift_detected,
        )

    total_area = max(1, new_w * new_h)
    changed_area = sum(b.area for b in merged_boxes)
    return DiffResult(
        status="changed",
        ssim_score=score,
        diff_score=diff_score,
        boxes=merged_boxes,
        image_width=new_w,
        image_height=new_h,
        changed_area_ratio=min(1.0, changed_area / total_area),
        shift_detected=shift_detected,
    )


def crop_regions(
    image: np.ndarray,
    boxes: list[BoundingBox],
    padding: int = 12,
) -> list[tuple[BoundingBox, np.ndarray]]:
    """Crop padded ROI patches for each detected bounding box."""
    img_h, img_w = image.shape[:2]
    crops: list[tuple[BoundingBox, np.ndarray]] = []
    for box in boxes:
        padded = box.padded(padding, img_w, img_h)
        patch = image[padded.y : padded.y2, padded.x : padded.x2]
        if patch.size > 0:
            crops.append((padded, patch))
    return crops


def save_diff_debug_image(
    image: np.ndarray,
    boxes: list[BoundingBox],
    output_path: Path,
    padding: int = 0,
) -> Path:
    """Save a copy of ``image`` with detected bounding boxes drawn in red."""
    annotated = image.copy()
    img_h, img_w = annotated.shape[:2]
    for idx, box in enumerate(boxes, start=1):
        draw_box = box.padded(padding, img_w, img_h) if padding > 0 else box
        cv2.rectangle(annotated, (draw_box.x, draw_box.y), (draw_box.x2, draw_box.y2), (0, 0, 255), 2)
        cv2.putText(
            annotated,
            f"ROI #{idx}",
            (draw_box.x, max(18, draw_box.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255),
            2,
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), annotated)
    return output_path
