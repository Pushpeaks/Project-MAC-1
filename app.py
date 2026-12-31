"""Full-fledged FastAPI application for visual-diff-sync (v3).

Provides:
  - Document Library (upload images/PDF/PPTX, update v2 versions, previews, diff overlays)
  - Persistent SQLite version history, analytics & CSV/JSON export
  - Conversational AI RAG chat with document scoping & persisted chat history
  - Interactive Live Diff Lab (SSIM, noise filter, ORB shift alignment, contour merging)
  - Real-time WebSocket sync logs, embedded folder watcher & background worker queue
  - Runtime Settings API (persisted in SQLite, API keys masked)
  - Graceful Qdrant Local / Docker / Cloud / In-Memory support
"""

from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import logging
import shutil
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from watchdog.observers import Observer

from benchmark import generate_deck
from src.config import Config
from src.database import AppDatabase
from src.diff_engine import (
    BoundingBox,
    compute_ssim_diff,
    crop_regions,
    detect_layout_regions,
    load_image,
)
from src.event_bus import event_bus
from src.ocr_extractor import OCRExtractor
from src.pipeline import ProcessReport, VisualDiffPipeline
from src.rag_answer import generate_rag_answer
from src.task_queue import TaskQueueManager
from src.vector_sync import SentenceTransformerEmbedder, VectorSync
from src.watcher import DebouncedSlideHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("visual_diff_app")

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
BENCHMARK_JSON = ROOT_DIR / "benchmark_results.json"
DEMO_ASSETS_DIR = ROOT_DIR / "benchmark_assets"
WEB_CACHE_DIR = ROOT_DIR / ".cache" / "web_demo"
DB_PATH = ROOT_DIR / ".cache" / "app_state.db"


class DiffParams(BaseModel):
    ssim_threshold: float = 0.999
    diff_binary_threshold: int = 35
    min_contour_area: int = 120
    merge_padding_x: int = 28
    merge_padding_y: int = 18
    crop_padding: int = 12
    gaussian_blur_kernel: int = 5
    morph_open_kernel: int = 3
    enable_shift_alignment: bool = True
    enable_layout_chunking: bool = True


class SettingsUpdate(BaseModel):
    ssim_threshold: float | None = None
    diff_binary_threshold: int | None = None
    min_contour_area: int | None = None
    merge_padding_x: int | None = None
    merge_padding_y: int | None = None
    crop_padding: int | None = None
    gaussian_blur_kernel: int | None = None
    morph_open_kernel: int | None = None
    debounce_seconds: float | None = None
    enable_shift_alignment: bool | None = None
    enable_layout_chunking: bool | None = None
    llm_provider: str | None = None
    gemini_model: str | None = None
    openai_model: str | None = None
    ollama_url: str | None = None
    ollama_model: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None


def _parse_bool(val: str) -> bool:
    return val.strip().lower() in {"1", "true", "yes", "on"}


class AppState:
    """Central runtime state with lazy ML models, SQLite persistence, Qdrant, watcher, and queue."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.config = Config()
        self.config.ensure_directories()

        self.demo_config = Config()
        self.demo_config.watch_dir = WEB_CACHE_DIR / "uploads"
        self.demo_config.snapshot_dir = WEB_CACHE_DIR / "snapshots"
        self.demo_config.rendered_dir = WEB_CACHE_DIR / "rendered_pages"
        self.demo_config.ensure_directories()

        self.db = AppDatabase(db_path=db_path)
        self._apply_saved_settings()

        self.ocr = OCRExtractor(
            languages=self.config.ocr_languages,
            gpu=self.config.ocr_gpu,
            min_confidence=self.config.ocr_min_confidence,
        )
        self.embedder = SentenceTransformerEmbedder(
            model_name=self.config.embedding_model,
            dimension=self.config.embedding_dim,
        )
        self.active_qdrant_mode: str = "uninitialized"
        self.vector_sync: VectorSync | None = None
        self.pipeline: VisualDiffPipeline | None = None

        self.queue = TaskQueueManager(
            backend=self.config.queue_backend,
            max_workers=self.config.worker_threads,
            bus=event_bus,
        )
        self._observer: Observer | None = None
        self._handler: DebouncedSlideHandler | None = None

    def _apply_saved_settings(self) -> None:
        saved = self.db.get_all_settings()
        float_fields = {"ssim_threshold", "debounce_seconds"}
        int_fields = {
            "diff_binary_threshold",
            "min_contour_area",
            "merge_padding_x",
            "merge_padding_y",
            "crop_padding",
            "gaussian_blur_kernel",
            "morph_open_kernel",
        }
        bool_fields = {"enable_shift_alignment", "enable_layout_chunking"}
        str_fields = {"llm_provider", "gemini_model", "openai_model", "ollama_url", "ollama_model", "gemini_api_key", "openai_api_key"}

        for k, v in saved.items():
            try:
                if k in float_fields:
                    setattr(self.config, k, float(v))
                elif k in int_fields:
                    setattr(self.config, k, int(v))
                elif k in bool_fields:
                    setattr(self.config, k, _parse_bool(v))
                elif k in str_fields:
                    setattr(self.config, k, v or None if k.endswith("_api_key") else v)
            except ValueError:
                logger.warning("Ignoring invalid saved setting %s=%r", k, v)

    def public_settings(self) -> dict[str, Any]:
        return {
            "qdrant_mode": self.active_qdrant_mode if self.active_qdrant_mode != "uninitialized" else self.config.qdrant_mode,
            "qdrant_collection": self.config.qdrant_collection,
            "embedding_model": self.config.embedding_model,
            "ssim_threshold": self.config.ssim_threshold,
            "diff_binary_threshold": self.config.diff_binary_threshold,
            "min_contour_area": self.config.min_contour_area,
            "merge_padding_x": self.config.merge_padding_x,
            "merge_padding_y": self.config.merge_padding_y,
            "crop_padding": self.config.crop_padding,
            "gaussian_blur_kernel": self.config.gaussian_blur_kernel,
            "morph_open_kernel": self.config.morph_open_kernel,
            "debounce_seconds": self.config.debounce_seconds,
            "enable_shift_alignment": self.config.enable_shift_alignment,
            "enable_layout_chunking": self.config.enable_layout_chunking,
            "llm_provider": self.config.llm_provider,
            "gemini_model": self.config.gemini_model,
            "openai_model": self.config.openai_model,
            "ollama_url": self.config.ollama_url,
            "ollama_model": self.config.ollama_model,
            "gemini_api_key_set": bool(self.config.gemini_api_key),
            "openai_api_key_set": bool(self.config.openai_api_key),
        }

    def update_settings(self, payload: SettingsUpdate) -> dict[str, Any]:
        updates = payload.model_dump(exclude_none=True)
        for key, value in updates.items():
            if key in {"gemini_api_key", "openai_api_key"} and value == "":
                continue  # Don't wipe existing secret on empty form submission
            setattr(self.config, key, value)
            self.db.set_setting(key, str(value))
        event_bus.publish("system", f"Updated runtime settings: {', '.join(updates.keys())}")
        return self.public_settings()

    def ensure_sample_assets(self) -> None:
        v1 = DEMO_ASSETS_DIR / "v1" / "slide_01.png"
        v2 = DEMO_ASSETS_DIR / "v2" / "slide_01.png"
        if not (v1.exists() and v2.exists()):
            logger.info("Generating sample 10-slide demo deck...")
            generate_deck(DEMO_ASSETS_DIR, edited_slides=2)

    def get_vector_sync(self) -> VectorSync:
        if self.vector_sync is not None:
            return self.vector_sync

        preferred = self.config.qdrant_mode
        if preferred == "docker":
            try:
                vs = VectorSync(
                    collection_name=self.config.qdrant_collection,
                    mode="docker",
                    url=self.config.qdrant_url,
                    api_key=self.config.qdrant_api_key,
                    embedder=self.embedder,
                )
                self.vector_sync = vs
                self.active_qdrant_mode = "docker"
                event_bus.publish("system", f"Connected to Qdrant server at {self.config.qdrant_url}")
                return vs
            except Exception as exc:
                logger.warning("Qdrant server unreachable (%s); falling back to in-memory.", exc)

        fallback_mode = "local" if preferred == "local" else "memory"
        vs = VectorSync(
            collection_name=self.config.qdrant_collection,
            mode=fallback_mode,
            local_path=self.config.qdrant_local_path,
            embedder=self.embedder,
        )
        self.vector_sync = vs
        self.active_qdrant_mode = fallback_mode
        label = "local persistent disk" if fallback_mode == "local" else "in-memory fallback"
        event_bus.publish("system", f"Qdrant ready ({label})")
        return vs

    def get_pipeline(self) -> VisualDiffPipeline:
        if self.pipeline is None:
            self.pipeline = VisualDiffPipeline(
                config=self.config,
                ocr=self.ocr,
                vector_sync=self.get_vector_sync(),
                save_debug_overlays=True,
                bus=event_bus,
            )
        return self.pipeline

    def record_report(self, report: ProcessReport, source_path: Path | None = None, doc_type: str = "image") -> None:
        vs = self.get_vector_sync()
        preview = None
        if source_path and source_path.exists() and source_path.suffix.lower() in self.config.supported_extensions:
            preview = str(source_path)
        else:
            snap = self.config.snapshot_dir / report.file_name
            if snap.exists():
                preview = str(snap)

        diff_candidate = self.config.snapshot_dir.parent / "debug_diffs" / report.file_name
        diff_path = str(diff_candidate) if diff_candidate.exists() else None

        self.db.record_sync_event(
            file_name=report.file_name,
            doc_type=doc_type,
            event_type=report.status,
            ssim_score=report.ssim_score,
            shift_detected=report.shift_detected,
            rois_count=report.regions_detected,
            changed_area_pct=report.changed_area_ratio * 100.0,
            upserted=report.sync_result.upserted,
            deleted_stale=report.sync_result.deleted_stale,
            chunk_count=vs.count_file(report.file_name),
            ocr_ms=report.ocr_ms,
            diff_ms=report.diff_ms,
            sync_ms=report.sync_ms,
            total_ms=report.total_ms,
            preview_path=preview,
            diff_path=diff_path,
        )

    def start_watcher(self) -> dict[str, Any]:
        if self._observer is not None and self._observer.is_alive():
            return {"running": True, "watch_dir": str(self.config.watch_dir)}
        pipeline = self.get_pipeline()
        self._handler = DebouncedSlideHandler(pipeline=pipeline, debounce_seconds=self.config.debounce_seconds)
        self._observer = Observer()
        self._observer.schedule(self._handler, str(self.config.watch_dir), recursive=True)
        self._observer.start()
        event_bus.publish("watcher_started", f"Live watcher started on '{self.config.watch_dir}' (images + PDF + PPTX)")
        return {"running": True, "watch_dir": str(self.config.watch_dir)}

    def stop_watcher(self) -> dict[str, Any]:
        if self._handler is not None:
            self._handler.cancel_all()
            self._handler = None
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
        event_bus.publish("watcher_stopped", "Live watcher stopped")
        return {"running": False, "watch_dir": str(self.config.watch_dir)}

    def watcher_running(self) -> bool:
        return self._observer is not None and self._observer.is_alive()

    def reset_demo(self) -> None:
        vs = self.get_vector_sync()
        if vs.client.collection_exists(self.config.qdrant_collection):
            vs.client.delete_collection(self.config.qdrant_collection)
        vs._ensure_collection()
        self.db.clear_all_data()
        for folder in (WEB_CACHE_DIR, self.config.snapshot_dir, self.config.snapshot_dir.parent / "debug_diffs"):
            if folder.exists():
                for item in folder.iterdir():
                    if item.name == ".gitkeep":
                        continue
                    if item.is_dir():
                        shutil.rmtree(item, ignore_errors=True)
                    else:
                        item.unlink(missing_ok=True)
        self.config.ensure_directories()
        self.demo_config.ensure_directories()
        event_bus.publish("system", "Cleared Qdrant collection, snapshots, and SQLite history")

    def list_points(self, file_name: str | None = None) -> list[dict[str, Any]]:
        vs = self.get_vector_sync()
        if file_name:
            batch = vs._list_file_points(file_name)
            return [{"id": str(pt.id), "payload": pt.payload or {}} for pt in batch]
        points: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            batch, offset = vs.client.scroll(
                collection_name=self.config.qdrant_collection,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in batch:
                points.append({"id": str(pt.id), "payload": pt.payload or {}})
            if offset is None:
                break
        points.sort(key=lambda p: (p["payload"].get("file_name", ""), p["payload"].get("timestamp", "")))
        return points


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    state.stop_watcher()
    state.queue.shutdown()


app = FastAPI(title="visual-diff-sync Application", version="3.0.0", lifespan=lifespan)


def _encode_png_data_url(image_bgr: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image_bgr)
    if not ok:
        raise ValueError("Failed to encode image as PNG.")
    return f"data:image/png;base64,{base64.b64encode(buf.tobytes()).decode('ascii')}"


def _decode_upload_image(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Could not decode image file. Upload a valid PNG/JPG/WEBP.")
    return img


def _draw_overlay(image_bgr: np.ndarray, boxes: list[BoundingBox], crop_padding: int = 12) -> np.ndarray:
    annotated = image_bgr.copy()
    img_h, img_w = annotated.shape[:2]
    dimmed = (annotated.astype(np.float32) * 0.55).astype(np.uint8)
    mask = np.zeros((img_h, img_w), dtype=np.uint8)

    padded_boxes: list[BoundingBox] = []
    for box in boxes:
        pbox = box.padded(crop_padding, img_w, img_h)
        padded_boxes.append(pbox)
        mask[pbox.y : pbox.y2, pbox.x : pbox.x2] = 255

    result = np.where(mask[:, :, None] == 255, annotated, dimmed)
    for idx, pbox in enumerate(padded_boxes, start=1):
        cv2.rectangle(result, (pbox.x, pbox.y), (pbox.x2, pbox.y2), (68, 68, 239), 3)
        label = f"ROI #{idx}  ({pbox.w}x{pbox.h})"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        tag_y = max(th + 10, pbox.y)
        cv2.rectangle(result, (pbox.x, tag_y - th - 10), (pbox.x + tw + 14, tag_y), (68, 68, 239), -1)
        cv2.putText(result, label, (pbox.x + 7, tag_y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)
    return result


def _preset_pair(preset_id: str) -> tuple[str, np.ndarray, np.ndarray]:
    state.ensure_sample_assets()
    if preset_id == "edited_slide":
        return ("slide_01.png", load_image(DEMO_ASSETS_DIR / "v1" / "slide_01.png"), load_image(DEMO_ASSETS_DIR / "v2" / "slide_01.png"))
    if preset_id == "edited_slide_2":
        return ("slide_02.png", load_image(DEMO_ASSETS_DIR / "v1" / "slide_02.png"), load_image(DEMO_ASSETS_DIR / "v2" / "slide_02.png"))
    if preset_id == "unchanged_slide":
        return ("slide_03.png", load_image(DEMO_ASSETS_DIR / "v1" / "slide_03.png"), load_image(DEMO_ASSETS_DIR / "v2" / "slide_03.png"))
    if preset_id == "jpeg_noise":
        v1 = load_image(DEMO_ASSETS_DIR / "v1" / "slide_04.png")
        ok, enc = cv2.imencode(".jpg", v1, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            raise HTTPException(status_code=500, detail="JPEG encode failed.")
        return ("slide_04.png", v1, cv2.imdecode(enc, cv2.IMREAD_COLOR))
    if preset_id == "shifted_slide":
        v1 = load_image(DEMO_ASSETS_DIR / "v1" / "slide_05.png")
        h, w = v1.shape[:2]
        v2 = cv2.warpAffine(v1, np.float32([[1, 0, 0], [0, 1, 24]]), (w, h), borderMode=cv2.BORDER_REPLICATE)
        return ("slide_05.png", v1, v2)
    raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_id}")


def _run_diff_payload(
    file_name: str,
    old_img: np.ndarray,
    new_img: np.ndarray,
    params: DiffParams,
    run_sync: bool,
) -> dict[str, Any]:
    t_diff = time.perf_counter()
    diff = compute_ssim_diff(
        old_image=old_img,
        new_image=new_img,
        ssim_threshold=params.ssim_threshold,
        diff_binary_threshold=params.diff_binary_threshold,
        min_contour_area=params.min_contour_area,
        merge_padding_x=params.merge_padding_x,
        merge_padding_y=params.merge_padding_y,
        gaussian_blur_kernel=params.gaussian_blur_kernel,
        morph_open_kernel=params.morph_open_kernel,
        enable_shift_alignment=params.enable_shift_alignment,
    )
    diff_ms = (time.perf_counter() - t_diff) * 1000.0

    overlay_img = _draw_overlay(new_img, diff.boxes, crop_padding=params.crop_padding) if diff.boxes else new_img
    crops = crop_regions(new_img, diff.boxes, padding=params.crop_padding)

    roi_items: list[dict[str, Any]] = []
    ocr_ms = 0.0
    sync_ms = 0.0
    sync_summary = {"upserted": 0, "deleted_stale": 0, "skipped_unchanged_hash": 0, "embedded_count": 0}
    baseline_seeded = False
    baseline_chunks_count = 0

    if run_sync:
        vs = state.get_vector_sync()
        existing = vs._list_file_points(file_name)
        if not existing:
            base_chunks = (
                state.ocr.extract_layout_chunks(file_name=file_name, image_bgr=old_img, crop_padding=params.crop_padding)
                if params.enable_layout_chunking
                else state.ocr.extract_full_image(file_name=file_name, image_bgr=old_img)
            )
            vs.sync_chunks(base_chunks, image_width=old_img.shape[1], image_height=old_img.shape[0])
            baseline_seeded = True
            baseline_chunks_count = len(base_chunks)
            event_bus.publish(
                "new_file",
                f"[BASELINE] Seeded {file_name} with {baseline_chunks_count} chunk(s)",
                {"file_name": file_name, "chunks": baseline_chunks_count},
            )

        # Save snapshot & diff overlay so Document Library always has live thumbnails.
        snap_path = state.config.snapshot_dir / file_name
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(snap_path), new_img)
        diff_out = state.config.snapshot_dir.parent / "debug_diffs" / file_name
        diff_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(diff_out), overlay_img)

        if diff.status == "changed" and diff.boxes:
            t_ocr = time.perf_counter()
            chunks = state.ocr.extract_regions(file_name=file_name, image_bgr=new_img, boxes=diff.boxes, crop_padding=params.crop_padding)
            ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

            t_sync = time.perf_counter()
            sr = vs.sync_chunks(chunks, image_width=new_img.shape[1], image_height=new_img.shape[0])
            sync_ms = (time.perf_counter() - t_sync) * 1000.0
            sync_summary = {
                "upserted": sr.upserted,
                "deleted_stale": sr.deleted_stale,
                "skipped_unchanged_hash": sr.skipped_unchanged_hash,
                "embedded_count": sr.embedded_count,
            }

            text_by_id = {c.bbox_id: c for c in chunks}
            for idx, (pbox, patch) in enumerate(crops, start=1):
                chunk = text_by_id.get(pbox.region_id())
                roi_items.append(
                    {
                        "index": idx,
                        "bbox_id": pbox.region_id(),
                        "bbox": pbox.as_dict(),
                        "crop_data_url": _encode_png_data_url(patch),
                        "text": chunk.text if chunk else "(no text detected)",
                        "confidence": round(chunk.confidence, 4) if chunk else 0.0,
                        "content_hash": chunk.content_hash if chunk else None,
                    }
                )
            event_bus.publish(
                "changed",
                f"[SYNC] {file_name} — {len(diff.boxes)} ROI ({diff.changed_area_ratio*100:.1f}% area), "
                f"shift={diff.shift_detected}, +{sr.upserted}/-{sr.deleted_stale} chunks ({ocr_ms:.0f}ms OCR)",
                {"file_name": file_name, "ssim_score": round(diff.ssim_score, 4), "shift": list(diff.shift_detected)},
            )
        else:
            event_bus.publish(
                "unchanged",
                f"[SKIP] {file_name} — SSIM {diff.ssim_score:.4f}, shift={diff.shift_detected}",
                {"file_name": file_name, "ssim_score": round(diff.ssim_score, 4), "shift": list(diff.shift_detected)},
            )

        state.db.record_sync_event(
            file_name=file_name,
            doc_type="image",
            event_type=diff.status,
            ssim_score=diff.ssim_score,
            shift_detected=diff.shift_detected,
            rois_count=len(diff.boxes),
            changed_area_pct=diff.changed_area_ratio * 100.0,
            upserted=sync_summary["upserted"],
            deleted_stale=sync_summary["deleted_stale"],
            chunk_count=vs.count_file(file_name),
            ocr_ms=ocr_ms,
            diff_ms=diff_ms,
            sync_ms=sync_ms,
            total_ms=diff_ms + ocr_ms + sync_ms,
            preview_path=str(snap_path),
            diff_path=str(diff_out) if diff.boxes else None,
        )
    else:
        for idx, (pbox, patch) in enumerate(crops, start=1):
            roi_items.append(
                {
                    "index": idx,
                    "bbox_id": pbox.region_id(),
                    "bbox": pbox.as_dict(),
                    "crop_data_url": _encode_png_data_url(patch),
                    "text": None,
                    "confidence": None,
                    "content_hash": None,
                }
            )

    total_ms = diff_ms + ocr_ms + sync_ms
    return {
        "file_name": file_name,
        "status": diff.status,
        "run_sync": run_sync,
        "baseline_seeded": baseline_seeded,
        "baseline_chunks_count": baseline_chunks_count,
        "ssim_score": round(diff.ssim_score, 4),
        "diff_score": round(diff.diff_score, 4),
        "shift_detected": list(diff.shift_detected),
        "changed_area_pct": round(diff.changed_area_ratio * 100.0, 2),
        "regions_detected": len(diff.boxes),
        "layout_regions_preview": len(detect_layout_regions(old_img)) if params.enable_layout_chunking else 1,
        "image_width": diff.image_width,
        "image_height": diff.image_height,
        "timings_ms": {"diff_ms": round(diff_ms, 1), "ocr_ms": round(ocr_ms, 1), "sync_ms": round(sync_ms, 1), "total_ms": round(total_ms, 1)},
        "sync": sync_summary,
        "images": {
            "old_data_url": _encode_png_data_url(old_img),
            "new_data_url": _encode_png_data_url(new_img),
            "overlay_data_url": _encode_png_data_url(overlay_img),
        },
        "rois": roi_items,
        "qdrant_mode": state.active_qdrant_mode,
        "total_points": state.get_vector_sync().count() if run_sync else None,
    }


def _extract_params(
    ssim_threshold: float,
    diff_binary_threshold: int,
    min_contour_area: int,
    merge_padding_x: int,
    merge_padding_y: int,
    crop_padding: int,
    gaussian_blur_kernel: int,
    morph_open_kernel: int,
    enable_shift_alignment: bool,
    enable_layout_chunking: bool,
) -> DiffParams:
    return DiffParams(
        ssim_threshold=ssim_threshold,
        diff_binary_threshold=diff_binary_threshold,
        min_contour_area=min_contour_area,
        merge_padding_x=merge_padding_x,
        merge_padding_y=merge_padding_y,
        crop_padding=crop_padding,
        gaussian_blur_kernel=gaussian_blur_kernel,
        morph_open_kernel=morph_open_kernel,
        enable_shift_alignment=enable_shift_alignment,
        enable_layout_chunking=enable_layout_chunking,
    )


# ─── Core & Health ────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"status": "ok", "version": "3.0.0", "qdrant_mode": state.active_qdrant_mode}


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    vs = state.get_vector_sync()
    benchmark_data = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8")) if BENCHMARK_JSON.exists() else None
    return {
        "qdrant_mode": state.active_qdrant_mode,
        "qdrant_url": state.config.qdrant_url,
        "collection": state.config.qdrant_collection,
        "embedding_model": state.config.embedding_model,
        "points_count": vs.count(),
        "watcher_running": state.watcher_running(),
        "watch_dir": str(state.config.watch_dir),
        "queue_backend": state.config.queue_backend,
        "llm_provider": state.config.llm_provider,
        "defaults": {
            "ssim_threshold": state.config.ssim_threshold,
            "diff_binary_threshold": state.config.diff_binary_threshold,
            "min_contour_area": state.config.min_contour_area,
            "merge_padding_x": state.config.merge_padding_x,
            "merge_padding_y": state.config.merge_padding_y,
            "crop_padding": state.config.crop_padding,
            "gaussian_blur_kernel": state.config.gaussian_blur_kernel,
            "morph_open_kernel": state.config.morph_open_kernel,
            "enable_shift_alignment": state.config.enable_shift_alignment,
            "enable_layout_chunking": state.config.enable_layout_chunking,
        },
        "analytics": state.db.get_analytics(),
        "benchmark": benchmark_data,
    }


# ─── Settings ─────────────────────────────────────────────────────────────────
@app.get("/api/settings")
def api_get_settings() -> dict[str, Any]:
    return state.public_settings()


@app.post("/api/settings")
def api_update_settings(payload: SettingsUpdate) -> dict[str, Any]:
    return state.update_settings(payload)


# ─── Document Library ─────────────────────────────────────────────────────────
@app.get("/api/documents")
def api_list_documents() -> dict[str, Any]:
    docs = state.db.list_documents()
    return {"count": len(docs), "documents": docs}


@app.get("/api/documents/{file_name:path}/chunks")
def api_document_chunks(file_name: str) -> dict[str, Any]:
    points = state.list_points(file_name=file_name)
    return {"file_name": file_name, "count": len(points), "chunks": points}


@app.get("/api/documents/{file_name:path}/history")
def api_document_history(file_name: str) -> dict[str, Any]:
    history = state.db.list_history(file_name=file_name, limit=50)
    return {"file_name": file_name, "history": history}


@app.get("/api/library/preview/{file_name:path}")
def api_document_preview(file_name: str) -> FileResponse:
    doc = state.db.get_document(file_name)
    candidates = [
        Path(doc["preview_path"]) if doc and doc.get("preview_path") else None,
        state.config.snapshot_dir / file_name,
        state.config.watch_dir / file_name,
    ]
    for path in candidates:
        if path and path.exists():
            return FileResponse(path)
    raise HTTPException(status_code=404, detail="Preview image not found.")


@app.get("/api/library/diff/{file_name:path}")
def api_document_diff(file_name: str) -> FileResponse:
    doc = state.db.get_document(file_name)
    candidates = [
        Path(doc["diff_path"]) if doc and doc.get("diff_path") else None,
        state.config.snapshot_dir.parent / "debug_diffs" / file_name,
    ]
    for path in candidates:
        if path and path.exists():
            return FileResponse(path)
    raise HTTPException(status_code=404, detail="Diff overlay not found yet (no edits detected).")


@app.post("/api/library/upload")
async def api_library_upload(
    file: UploadFile = File(...),
    target_name: str = Form(""),
) -> dict[str, Any]:
    """Upload a real image, PDF, or PPTX into watched_docs/ (creates or diffs v2 against v1!)."""
    raw_name = Path(target_name.strip() or file.filename or "upload.png").name
    ext = Path(raw_name).suffix.lower()
    is_img = ext in state.config.supported_extensions
    is_doc = ext in state.config.supported_doc_extensions
    if not (is_img or is_doc):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: images, .pdf, .pptx",
        )

    dest = state.config.watch_dir / raw_name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(await file.read())

    def _job() -> dict[str, Any]:
        pipeline = state.get_pipeline()
        if is_doc:
            reports = pipeline.process_document(dest)
            for r in reports:
                state.record_report(r, doc_type=ext.lstrip("."))
            return {
                "file_name": raw_name,
                "pages": len(reports),
                "statuses": [{"file": r.file_name, "status": r.status, "upserted": r.sync_result.upserted} for r in reports],
            }
        report = pipeline.process_file(dest, file_key=raw_name)
        state.record_report(report, source_path=dest, doc_type="image")
        return {
            "file_name": report.file_name,
            "status": report.status,
            "ssim_score": round(report.ssim_score, 4),
            "rois": report.regions_detected,
            "upserted": report.sync_result.upserted,
            "ocr_ms": round(report.ocr_ms, 1),
        }

    job = state.queue.submit_local(kind="library_upload", target=raw_name, fn=_job)
    return {"queued": True, "file_name": raw_name, "job": job.to_dict()}


@app.post("/api/library/seed-demo")
def api_library_seed_demo() -> dict[str, Any]:
    """Copy 3 sample v1 slides into watched_docs/ and queue them to populate the Library."""
    state.ensure_sample_assets()
    queued_jobs = []
    for name in ("slide_01.png", "slide_02.png", "slide_03.png"):
        src = DEMO_ASSETS_DIR / "v1" / name
        dst = state.config.watch_dir / name
        shutil.copy2(src, dst)

        def _make_job(p: Path, key: str):
            def _run() -> dict[str, Any]:
                pipeline = state.get_pipeline()
                report = pipeline.process_file(p, file_key=key)
                state.record_report(report, source_path=p, doc_type="image")
                return {"file_name": key, "status": report.status, "chunks": report.sync_result.upserted}
            return _run

        job = state.queue.submit_local(kind="seed_demo", target=name, fn=_make_job(dst, name))
        queued_jobs.append(job.to_dict())
    return {"queued": len(queued_jobs), "jobs": queued_jobs}


@app.delete("/api/documents/{file_name:path}")
def api_delete_document(file_name: str) -> dict[str, Any]:
    vs = state.get_vector_sync()
    vs.delete_file(file_name)
    for p in (
        state.config.watch_dir / file_name,
        state.config.snapshot_dir / file_name,
        state.config.snapshot_dir.parent / "debug_diffs" / file_name,
    ):
        if p.exists():
            p.unlink(missing_ok=True)
    state.db.delete_document(file_name)
    event_bus.publish("deleted", f"[DELETE] Removed document & vectors: {file_name}", {"file_name": file_name})
    return {"deleted": file_name, "points_count": vs.count()}


# ─── Analytics & Export ───────────────────────────────────────────────────────
@app.get("/api/analytics")
def api_analytics() -> dict[str, Any]:
    return {
        "stats": state.db.get_analytics(),
        "history": state.db.list_history(limit=30),
        "benchmark": json.loads(BENCHMARK_JSON.read_text(encoding="utf-8")) if BENCHMARK_JSON.exists() else None,
    }


@app.get("/api/history")
def api_history(limit: int = 100) -> dict[str, Any]:
    return {"history": state.db.list_history(limit=limit)}


@app.get("/api/history/export")
def api_export_history(format: str = "json"):
    rows = state.db.list_history(limit=1000)
    if format.lower() == "csv":
        buf = io.StringIO()
        if rows:
            writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=visual_diff_sync_history.csv"},
        )
    return StreamingResponse(
        iter([json.dumps(rows, indent=2)]),
        media_type="application/json",
        headers={"Content-Disposition": "attachment; filename=visual_diff_sync_history.json"},
    )


# ─── Live Diff Lab Presets & Compare ──────────────────────────────────────────
@app.get("/api/points")
def api_points() -> dict[str, Any]:
    points = state.list_points()
    return {"count": len(points), "points": points, "qdrant_mode": state.active_qdrant_mode}


@app.post("/api/demo/preset")
def api_demo_preset(
    preset_id: str = Form(...),
    run_sync: bool = Form(True),
    ssim_threshold: float = Form(0.999),
    diff_binary_threshold: int = Form(35),
    min_contour_area: int = Form(120),
    merge_padding_x: int = Form(28),
    merge_padding_y: int = Form(18),
    crop_padding: int = Form(12),
    gaussian_blur_kernel: int = Form(5),
    morph_open_kernel: int = Form(3),
    enable_shift_alignment: bool = Form(True),
    enable_layout_chunking: bool = Form(True),
) -> dict[str, Any]:
    file_name, old_img, new_img = _preset_pair(preset_id)
    params = _extract_params(
        ssim_threshold, diff_binary_threshold, min_contour_area, merge_padding_x, merge_padding_y,
        crop_padding, gaussian_blur_kernel, morph_open_kernel, enable_shift_alignment, enable_layout_chunking,
    )
    return _run_diff_payload(file_name, old_img, new_img, params=params, run_sync=run_sync)


@app.post("/api/demo/compare")
async def api_demo_compare(
    old_file: UploadFile = File(...),
    new_file: UploadFile = File(...),
    file_name: str = Form(""),
    run_sync: bool = Form(True),
    ssim_threshold: float = Form(0.999),
    diff_binary_threshold: int = Form(35),
    min_contour_area: int = Form(120),
    merge_padding_x: int = Form(28),
    merge_padding_y: int = Form(18),
    crop_padding: int = Form(12),
    gaussian_blur_kernel: int = Form(5),
    morph_open_kernel: int = Form(3),
    enable_shift_alignment: bool = Form(True),
    enable_layout_chunking: bool = Form(True),
) -> dict[str, Any]:
    old_img = _decode_upload_image(await old_file.read())
    new_img = _decode_upload_image(await new_file.read())
    name = (file_name or new_file.filename or "custom_slide.png").strip()
    params = _extract_params(
        ssim_threshold, diff_binary_threshold, min_contour_area, merge_padding_x, merge_padding_y,
        crop_padding, gaussian_blur_kernel, morph_open_kernel, enable_shift_alignment, enable_layout_chunking,
    )
    return _run_diff_payload(name, old_img, new_img, params=params, run_sync=run_sync)


@app.post("/api/demo/upload-doc")
async def api_upload_doc(doc_file: UploadFile = File(...)) -> dict[str, Any]:
    return await api_library_upload(file=doc_file, target_name="")


# ─── Worker Queue ─────────────────────────────────────────────────────────────
@app.post("/api/jobs/preset")
def api_queue_preset(preset_id: str = Form("edited_slide")) -> dict[str, Any]:
    file_name, old_img, new_img = _preset_pair(preset_id)
    params = DiffParams(
        ssim_threshold=state.config.ssim_threshold,
        diff_binary_threshold=state.config.diff_binary_threshold,
        min_contour_area=state.config.min_contour_area,
        merge_padding_x=state.config.merge_padding_x,
        merge_padding_y=state.config.merge_padding_y,
        crop_padding=state.config.crop_padding,
        gaussian_blur_kernel=state.config.gaussian_blur_kernel,
        morph_open_kernel=state.config.morph_open_kernel,
        enable_shift_alignment=state.config.enable_shift_alignment,
        enable_layout_chunking=state.config.enable_layout_chunking,
    )

    def _job() -> dict[str, Any]:
        out = _run_diff_payload(file_name, old_img, new_img, params=params, run_sync=True)
        return {
            "file_name": out["file_name"],
            "status": out["status"],
            "ssim_score": out["ssim_score"],
            "regions_detected": out["regions_detected"],
            "upserted": out["sync"]["upserted"],
            "timings_ms": out["timings_ms"],
        }

    job = state.queue.submit_local(kind="visual_diff_sync", target=file_name, fn=_job)
    return {"queued": True, "job": job.to_dict()}


@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    return {"backend": state.config.queue_backend, "jobs": state.queue.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str) -> dict[str, Any]:
    rec = state.queue.get_job(job_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return rec


# ─── Search & Conversational RAG Chat ─────────────────────────────────────────
@app.get("/api/search")
def api_search(q: str, limit: int = 5, file_name: str | None = None) -> dict[str, Any]:
    query = q.strip()
    if not query:
        return {"query": query, "hits": []}
    vs = state.get_vector_sync()
    scope = file_name.strip() if file_name and file_name.strip() not in {"", "all"} else None
    hits = vs.search(query=query, limit=max(1, min(20, limit)), file_name=scope)
    return {"query": query, "file_filter": scope, "hits": hits, "qdrant_mode": state.active_qdrant_mode}


@app.get("/api/ask")
def api_ask(q: str, limit: int = 5, file_name: str | None = None) -> dict[str, Any]:
    question = q.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    vs = state.get_vector_sync()
    scope = file_name.strip() if file_name and file_name.strip() not in {"", "all"} else None
    hits = vs.search(query=question, limit=max(1, min(10, limit)), file_name=scope)
    rag = generate_rag_answer(question=question, hits=hits, config=state.config)
    saved = state.db.add_chat_message(
        question=rag.question,
        answer=rag.answer,
        provider=rag.provider,
        file_filter=scope,
        sources=rag.sources,
    )
    return saved


@app.get("/api/chat/history")
def api_chat_history(limit: int = 50) -> dict[str, Any]:
    return {"messages": state.db.list_chat_history(limit=limit)}


@app.delete("/api/chat/history")
def api_clear_chat() -> dict[str, Any]:
    state.db.clear_chat_history()
    return {"cleared": True}


# ─── Live Watcher & WebSocket Events ──────────────────────────────────────────
@app.post("/api/watcher/start")
def api_watcher_start() -> dict[str, Any]:
    return state.start_watcher()


@app.post("/api/watcher/stop")
def api_watcher_stop() -> dict[str, Any]:
    return state.stop_watcher()


@app.get("/api/watcher/status")
def api_watcher_status() -> dict[str, Any]:
    return {"running": state.watcher_running(), "watch_dir": str(state.config.watch_dir)}


@app.get("/api/events")
def api_events(limit: int = 50) -> dict[str, Any]:
    return {"events": event_bus.history(limit=limit)}


@app.websocket("/ws/events")
async def ws_events(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    queue = event_bus.subscribe(loop)
    try:
        for item in event_bus.history(limit=30):
            await websocket.send_json(item)
        while True:
            event = await queue.get()
            await websocket.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        event_bus.unsubscribe(queue)


@app.delete("/api/points/{file_name:path}")
def api_delete_file(file_name: str) -> dict[str, Any]:
    return api_delete_document(file_name)


@app.post("/api/reset")
def api_reset() -> dict[str, Any]:
    state.reset_demo()
    return {"status": "reset", "points_count": state.get_vector_sync().count()}


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


if __name__ == "__main__":
    import uvicorn

    WEB_DIR.mkdir(parents=True, exist_ok=True)
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
