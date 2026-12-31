"""Selective OCR extractor powered by EasyOCR operating on cropped ROIs."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np

from .diff_engine import BoundingBox, compute_content_hash, crop_regions, detect_layout_regions

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OCRChunk:
    """Text extracted from a single changed region (or full page on first ingest)."""

    file_name: str
    bbox_id: str
    bbox: BoundingBox
    text: str
    confidence: float
    content_hash: str
    timestamp: str
    is_full_page: bool = False

    def to_payload(self, image_width: int, image_height: int) -> dict[str, Any]:
        """Serialize chunk metadata into a Qdrant point payload."""
        return {
            "file_name": self.file_name,
            "bbox_id": self.bbox_id,
            "bbox": self.bbox.as_dict(),
            "image_width": image_width,
            "image_height": image_height,
            "text": self.text,
            "confidence": round(self.confidence, 4),
            "content_hash": self.content_hash,
            "timestamp": self.timestamp,
            "is_full_page": self.is_full_page,
        }


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OCRExtractor:
    """Lazy-loading EasyOCR wrapper that extracts text from cropped patches only."""

    def __init__(
        self,
        languages: list[str] | None = None,
        gpu: bool = False,
        min_confidence: float = 0.30,
    ) -> None:
        self.languages = languages or ["en"]
        self.gpu = gpu
        self.min_confidence = min_confidence
        self._reader: Any | None = None

    @property
    def reader(self) -> Any:
        if self._reader is None:
            import easyocr  # Lazy import keeps startup/tests fast

            logger.info("Loading EasyOCR reader (languages=%s, gpu=%s)...", self.languages, self.gpu)
            self._reader = easyocr.Reader(self.languages, gpu=self.gpu, verbose=False)
        return self._reader

    def extract_text_from_image(self, image_bgr: np.ndarray) -> tuple[str, float]:
        """Run EasyOCR on a single BGR patch and return ``(text, mean_confidence)``."""
        results = self.reader.readtext(image_bgr, detail=1, paragraph=False)
        if not results:
            return "", 0.0

        items: list[tuple[float, float, str, float]] = []
        for entry in results:
            quad, text, conf = entry
            cleaned = str(text).strip()
            confidence = float(conf)
            if not cleaned or confidence < self.min_confidence:
                continue
            ys = [pt[1] for pt in quad]
            xs = [pt[0] for pt in quad]
            items.append((min(ys), min(xs), cleaned, confidence))

        if not items:
            return "", 0.0

        # Group items roughly into visual lines (top-to-bottom, left-to-right).
        items.sort(key=lambda item: (round(item[0] / 14) * 14, item[1]))
        merged_text = " ".join(item[2] for item in items)
        mean_conf = sum(item[3] for item in items) / len(items)
        return merged_text, mean_conf

    def extract_regions(
        self,
        file_name: str,
        image_bgr: np.ndarray,
        boxes: list[BoundingBox],
        crop_padding: int = 12,
        timestamp: str | None = None,
    ) -> list[OCRChunk]:
        """Crop each bounding box with padding and run OCR only on those patches."""
        ts = timestamp or utc_now_iso()
        chunks: list[OCRChunk] = []

        for padded_box, patch in crop_regions(image_bgr, boxes, padding=crop_padding):
            text, conf = self.extract_text_from_image(patch)
            if not text:
                continue
            chunks.append(
                OCRChunk(
                    file_name=file_name,
                    bbox_id=padded_box.region_id(),
                    bbox=padded_box,
                    text=text,
                    confidence=conf,
                    content_hash=compute_content_hash(text),
                    timestamp=ts,
                    is_full_page=False,
                )
            )
        return chunks

    def extract_layout_chunks(
        self,
        file_name: str,
        image_bgr: np.ndarray,
        crop_padding: int = 12,
        timestamp: str | None = None,
    ) -> list[OCRChunk]:
        """Split a newly ingested slide into layout/paragraph blocks and OCR each region."""
        boxes = detect_layout_regions(image_bgr)
        chunks = self.extract_regions(
            file_name=file_name,
            image_bgr=image_bgr,
            boxes=boxes,
            crop_padding=crop_padding,
            timestamp=timestamp,
        )
        if chunks:
            return chunks
        return self.extract_full_image(file_name=file_name, image_bgr=image_bgr, timestamp=timestamp)

    def extract_full_image(
        self,
        file_name: str,
        image_bgr: np.ndarray,
        timestamp: str | None = None,
    ) -> list[OCRChunk]:
        """Run OCR over the entire image (used on first ingest & baseline benchmark)."""
        ts = timestamp or utc_now_iso()
        img_h, img_w = image_bgr.shape[:2]
        full_box = BoundingBox(x=0, y=0, w=img_w, h=img_h)
        text, conf = self.extract_text_from_image(image_bgr)
        if not text:
            return []
        return [
            OCRChunk(
                file_name=file_name,
                bbox_id="full_page",
                bbox=full_box,
                text=text,
                confidence=conf,
                content_hash=compute_content_hash(text),
                timestamp=ts,
                is_full_page=True,
            )
        ]
