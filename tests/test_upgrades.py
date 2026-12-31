"""Tests covering noise filtering, shift alignment, layout chunking, PDF/PPTX, RAG, events, and queue."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from src.config import Config
from src.diff_engine import compute_ssim_diff, detect_layout_regions
from src.doc_converter import render_document_to_images
from src.event_bus import EventBus
from src.rag_answer import generate_rag_answer
from src.task_queue import TaskQueueManager


def _make_sample_slide() -> np.ndarray:
    img = np.full((720, 1280, 3), 248, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (1280, 110), (30, 41, 59), -1)
    cv2.putText(img, "Slide 1: Architecture Overview", (60, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
    cv2.putText(img, "Section A: Fast Visual Diffing", (60, 220), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 23, 42), 2)
    cv2.putText(img, "OpenCV SSIM skips unchanged pages quickly.", (60, 265), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (51, 65, 85), 2)
    cv2.putText(img, "Section B: Incremental Vector Sync", (60, 480), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (15, 23, 42), 2)
    cv2.putText(img, "Target latency is 120ms per updated ROI.", (60, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (37, 99, 235), 2)
    return img


def test_jpeg_noise_filtered_with_blur_and_morph_open() -> None:
    slide = _make_sample_slide()
    ok, encoded = cv2.imencode(".jpg", slide, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    assert ok
    noisy = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    result = compute_ssim_diff(
        slide,
        noisy,
        ssim_threshold=0.999,
        diff_binary_threshold=35,
        min_contour_area=120,
        gaussian_blur_kernel=5,
        morph_open_kernel=3,
    )
    assert result.status == "unchanged"
    assert result.boxes == []


def test_shift_tolerant_alignment_handles_vertical_shift() -> None:
    slide = _make_sample_slide()
    h, w = slide.shape[:2]
    mat = np.float32([[1, 0, 0], [0, 1, 24]])
    shifted = cv2.warpAffine(slide, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)

    result = compute_ssim_diff(
        slide,
        shifted,
        enable_shift_alignment=True,
        gaussian_blur_kernel=5,
        morph_open_kernel=3,
    )
    # Shift should be detected (~24px in y) and compensated before diffing.
    assert abs(result.shift_detected[1] - 24) <= 2
    assert result.changed_area_ratio < 0.08


def test_layout_chunking_splits_slide_into_multiple_regions() -> None:
    slide = _make_sample_slide()
    regions = detect_layout_regions(slide)
    assert len(regions) >= 2


def test_pdf_rendering_creates_page_pngs(tmp_path: Path) -> None:
    import pymupdf

    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page(width=640, height=360)
        page.insert_text((60, 100), f"PDF Test Page {i + 1}", fontsize=24)
    doc.save(str(pdf_path))
    doc.close()

    pages = render_document_to_images(pdf_path, output_dir=tmp_path / "rendered", dpi=96)
    assert len(pages) == 2
    assert all(p.exists() and p.stat().st_size > 0 for p in pages)


def test_pptx_rendering_creates_slide_pngs(tmp_path: Path) -> None:
    from pptx import Presentation

    pptx_path = tmp_path / "deck.pptx"
    prs = Presentation()
    for i in range(2):
        slide = prs.slides.add_slide(prs.slide_layouts[1])
        slide.shapes.title.text = f"PPTX Slide {i + 1}"
        slide.placeholders[1].text = "Incremental RAG indexing test."
    prs.save(str(pptx_path))

    pages = render_document_to_images(pptx_path, output_dir=tmp_path / "rendered_pptx", dpi=96)
    assert len(pages) == 2
    assert all(p.exists() and p.stat().st_size > 0 for p in pages)


def test_rag_answer_extractive_fallback_cites_sources() -> None:
    cfg = Config(llm_provider="extractive")
    hits = [
        {
            "id": "abc",
            "score": 0.91,
            "payload": {
                "file_name": "slide_01.png",
                "bbox_id": "r_32_448_1184_192",
                "text": "Approved v2: Slide 1 updated latency target to 120ms.",
            },
        }
    ]
    rag = generate_rag_answer("What is the latency target?", hits, cfg)
    assert rag.provider == "extractive-local"
    assert "120ms" in rag.answer
    assert "slide_01.png" in rag.answer


def test_event_bus_and_task_queue_lifecycle() -> None:
    bus = EventBus()
    queue = TaskQueueManager(backend="thread", max_workers=1, bus=bus)
    job = queue.submit_local("test", "slide_01.png", lambda: {"ok": True})

    deadline = time.time() + 5.0
    rec = queue.get_job(job.job_id)
    while rec and rec["status"] in {"queued", "running"} and time.time() < deadline:
        time.sleep(0.05)
        rec = queue.get_job(job.job_id)

    queue.shutdown()
    assert rec is not None and rec["status"] == "completed"
    assert rec["result"] == {"ok": True}
    types = [e["type"] for e in bus.history()]
    assert "job_queued" in types and "job_completed" in types
