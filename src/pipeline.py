"""Orchestrates snapshot caching, PDF/PPTX rendering, SSIM diffing, layout chunking, OCR, and Qdrant sync."""

from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

from .config import Config
from .diff_engine import DiffStatus, compute_ssim_diff, load_image, save_diff_debug_image
from .doc_converter import render_document_to_images
from .event_bus import EventBus, event_bus
from .ocr_extractor import OCRExtractor
from .vector_sync import SyncResult, VectorSync

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ProcessReport:
    """Telemetry returned after processing a single modified or newly added image."""

    file_name: str
    status: DiffStatus
    ssim_score: float
    diff_score: float
    regions_detected: int
    changed_area_ratio: float
    chunks_extracted: int
    sync_result: SyncResult
    diff_ms: float
    ocr_ms: float
    sync_ms: float
    total_ms: float
    extracted_chars: int = 0
    shift_detected: tuple[int, int] = (0, 0)
    layout_chunked: bool = False


class VisualDiffPipeline:
    """End-to-end incremental pipeline: Watch -> Render -> SSIM Diff -> Crop OCR -> Qdrant Sync."""

    def __init__(
        self,
        config: Config,
        ocr: OCRExtractor | None = None,
        vector_sync: VectorSync | None = None,
        save_debug_overlays: bool = False,
        bus: EventBus | None = None,
    ) -> None:
        self.config = config
        self.config.ensure_directories()

        self.ocr = ocr or OCRExtractor(
            languages=config.ocr_languages,
            gpu=config.ocr_gpu,
            min_confidence=config.ocr_min_confidence,
        )
        self.vector_sync = vector_sync or VectorSync(
            collection_name=config.qdrant_collection,
            mode=config.qdrant_mode,
            url=config.qdrant_url,
            api_key=config.qdrant_api_key,
            local_path=config.qdrant_local_path,
        )
        self.save_debug_overlays = save_debug_overlays
        self.bus = bus or event_bus

    def _relative_key(self, file_path: Path) -> str:
        """Return a stable forward-slash relative path for IDs and snapshot mirroring."""
        resolved = file_path.resolve()
        for base in (self.config.watch_dir.resolve(), self.config.rendered_dir.resolve()):
            try:
                return resolved.relative_to(base).as_posix()
            except ValueError:
                continue
        return file_path.name

    def _snapshot_path(self, rel_key: str) -> Path:
        return self.config.snapshot_dir / rel_key

    def _save_snapshot(self, source_path: Path, rel_key: str) -> Path:
        target = self._snapshot_path(rel_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target)
        return target

    def process_file(self, file_path: Path, file_key: str | None = None) -> ProcessReport:
        """Process a newly added or modified image through the visual-diff pipeline."""
        start_total = time.perf_counter()
        rel_key = file_key or self._relative_key(file_path)
        snapshot_path = self._snapshot_path(rel_key)

        new_image = load_image(file_path)
        img_h, img_w = new_image.shape[:2]

        # First-time ingestion: optionally split into layout regions for cleaner future edits.
        if not snapshot_path.exists():
            t_ocr = time.perf_counter()
            if self.config.enable_layout_chunking:
                chunks = self.ocr.extract_layout_chunks(
                    file_name=rel_key,
                    image_bgr=new_image,
                    crop_padding=self.config.crop_padding,
                )
            else:
                chunks = self.ocr.extract_full_image(file_name=rel_key, image_bgr=new_image)
            ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

            t_sync = time.perf_counter()
            sync_result = self.vector_sync.sync_chunks(chunks, image_width=img_w, image_height=img_h)
            sync_ms = (time.perf_counter() - t_sync) * 1000.0

            self._save_snapshot(file_path, rel_key)
            total_ms = (time.perf_counter() - start_total) * 1000.0

            logger.info(
                "[NEW] %s | %s | chunks=%d | ocr=%.1fms | sync=%.1fms",
                rel_key,
                "layout-chunked" if self.config.enable_layout_chunking else "full-page",
                sync_result.upserted,
                ocr_ms,
                sync_ms,
            )
            self.bus.publish(
                "new_file",
                f"[NEW] {rel_key} — {sync_result.upserted} chunk(s) indexed ({ocr_ms:.0f}ms OCR)",
                {"file_name": rel_key, "chunks": sync_result.upserted, "layout_chunked": self.config.enable_layout_chunking},
            )
            return ProcessReport(
                file_name=rel_key,
                status="new_file",
                ssim_score=0.0,
                diff_score=1.0,
                regions_detected=len(chunks),
                changed_area_ratio=1.0,
                chunks_extracted=len(chunks),
                sync_result=sync_result,
                diff_ms=0.0,
                ocr_ms=ocr_ms,
                sync_ms=sync_ms,
                total_ms=total_ms,
                extracted_chars=sum(len(c.text) for c in chunks),
                layout_chunked=self.config.enable_layout_chunking,
            )

        # Incremental update: compare old snapshot vs new image with noise-filtered, shift-aligned SSIM.
        old_image = load_image(snapshot_path)
        t_diff = time.perf_counter()
        diff = compute_ssim_diff(
            old_image=old_image,
            new_image=new_image,
            ssim_threshold=self.config.ssim_threshold,
            diff_binary_threshold=self.config.diff_binary_threshold,
            min_contour_area=self.config.min_contour_area,
            merge_padding_x=self.config.merge_padding_x,
            merge_padding_y=self.config.merge_padding_y,
            gaussian_blur_kernel=self.config.gaussian_blur_kernel,
            morph_open_kernel=self.config.morph_open_kernel,
            enable_shift_alignment=self.config.enable_shift_alignment,
        )
        diff_ms = (time.perf_counter() - t_diff) * 1000.0

        if diff.status == "unchanged":
            total_ms = (time.perf_counter() - start_total) * 1000.0
            logger.info(
                "[SKIP] %s | ssim=%.4f | shift=%s | minor noise ignored | diff=%.1fms",
                rel_key,
                diff.ssim_score,
                diff.shift_detected,
                diff_ms,
            )
            self.bus.publish(
                "unchanged",
                f"[SKIP] {rel_key} — SSIM {diff.ssim_score:.4f} (noise/identical ignored)",
                {"file_name": rel_key, "ssim_score": round(diff.ssim_score, 4), "shift": list(diff.shift_detected)},
            )
            return ProcessReport(
                file_name=rel_key,
                status="unchanged",
                ssim_score=diff.ssim_score,
                diff_score=diff.diff_score,
                regions_detected=0,
                changed_area_ratio=0.0,
                chunks_extracted=0,
                sync_result=SyncResult(),
                diff_ms=diff_ms,
                ocr_ms=0.0,
                sync_ms=0.0,
                total_ms=total_ms,
                shift_detected=diff.shift_detected,
            )

        if self.save_debug_overlays:
            debug_path = self.config.snapshot_dir.parent / "debug_diffs" / rel_key
            save_diff_debug_image(new_image, diff.boxes, debug_path, padding=self.config.crop_padding)

        t_ocr = time.perf_counter()
        chunks = self.ocr.extract_regions(
            file_name=rel_key,
            image_bgr=new_image,
            boxes=diff.boxes,
            crop_padding=self.config.crop_padding,
        )
        ocr_ms = (time.perf_counter() - t_ocr) * 1000.0

        t_sync = time.perf_counter()
        sync_result = self.vector_sync.sync_chunks(chunks, image_width=img_w, image_height=img_h)
        sync_ms = (time.perf_counter() - t_sync) * 1000.0

        self._save_snapshot(file_path, rel_key)
        total_ms = (time.perf_counter() - start_total) * 1000.0

        logger.info(
            "[SYNC] %s | ssim=%.4f | shift=%s | rois=%d (%.1f%% area) | upserted=%d stale_deleted=%d | "
            "diff=%.1fms ocr=%.1fms sync=%.1fms",
            rel_key,
            diff.ssim_score,
            diff.shift_detected,
            len(diff.boxes),
            diff.changed_area_ratio * 100.0,
            sync_result.upserted,
            sync_result.deleted_stale,
            diff_ms,
            ocr_ms,
            sync_ms,
        )
        self.bus.publish(
            "changed",
            f"[SYNC] {rel_key} — {len(diff.boxes)} ROI ({diff.changed_area_ratio*100:.1f}% area), "
            f"+{sync_result.upserted}/-{sync_result.deleted_stale} chunks in {total_ms:.0f}ms",
            {
                "file_name": rel_key,
                "ssim_score": round(diff.ssim_score, 4),
                "rois": len(diff.boxes),
                "changed_area_pct": round(diff.changed_area_ratio * 100.0, 2),
                "upserted": sync_result.upserted,
                "deleted_stale": sync_result.deleted_stale,
                "shift": list(diff.shift_detected),
            },
        )
        return ProcessReport(
            file_name=rel_key,
            status="changed",
            ssim_score=diff.ssim_score,
            diff_score=diff.diff_score,
            regions_detected=len(diff.boxes),
            changed_area_ratio=diff.changed_area_ratio,
            chunks_extracted=len(chunks),
            sync_result=sync_result,
            diff_ms=diff_ms,
            ocr_ms=ocr_ms,
            sync_ms=sync_ms,
            total_ms=total_ms,
            extracted_chars=sum(len(c.text) for c in chunks),
            shift_detected=diff.shift_detected,
        )

    def process_document(self, doc_path: Path) -> list[ProcessReport]:
        """Render a PDF/PPTX into page PNGs and run each page through the incremental pipeline."""
        pages = render_document_to_images(
            doc_path=doc_path,
            output_dir=self.config.rendered_dir,
            dpi=self.config.pdf_render_dpi,
        )
        self.bus.publish(
            "doc_rendered",
            f"[DOC] Rendered {len(pages)} page(s) from {doc_path.name}",
            {"document": doc_path.name, "pages": len(pages)},
        )
        reports: list[ProcessReport] = []
        for page_path in pages:
            page_key = f"{doc_path.name}/{page_path.name}"
            reports.append(self.process_file(page_path, file_key=page_key))
        return reports

    def handle_deleted_file(self, file_path: Path) -> None:
        """Remove snapshot and Qdrant vectors for a deleted watched image or document."""
        if file_path.suffix.lower() in self.config.supported_doc_extensions:
            rendered_folder = self.config.rendered_dir / file_path.stem
            if rendered_folder.exists():
                for page in rendered_folder.glob("*.png"):
                    page_key = f"{file_path.name}/{page.name}"
                    snap = self._snapshot_path(page_key)
                    if snap.exists():
                        snap.unlink()
                    self.vector_sync.delete_file(page_key)
                shutil.rmtree(rendered_folder, ignore_errors=True)
            self.bus.publish("deleted", f"[DELETE] Removed rendered pages & vectors for {file_path.name}")
            return

        rel_key = self._relative_key(file_path)
        snapshot_path = self._snapshot_path(rel_key)
        if snapshot_path.exists():
            snapshot_path.unlink()
        self.vector_sync.delete_file(rel_key)
        self.bus.publish("deleted", f"[DELETE] {rel_key} — snapshot and vectors removed", {"file_name": rel_key})
        logger.info("[DELETE] %s | removed snapshot and Qdrant points", rel_key)
