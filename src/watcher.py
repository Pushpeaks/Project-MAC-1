"""Folder watcher powered by watchdog with per-file debounce and PDF/PPTX auto-support."""

from __future__ import annotations

import argparse
import logging
import threading
import time
from pathlib import Path

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from .config import Config
from .event_bus import event_bus
from .pipeline import VisualDiffPipeline

logger = logging.getLogger(__name__)


class DebouncedSlideHandler(FileSystemEventHandler):
    """Coalesces burst OS file-save events into a single pipeline trigger."""

    def __init__(self, pipeline: VisualDiffPipeline, debounce_seconds: float = 1.0) -> None:
        super().__init__()
        self.pipeline = pipeline
        self.debounce_seconds = debounce_seconds
        self.image_exts = {ext.lower() for ext in pipeline.config.supported_extensions}
        self.doc_exts = {ext.lower() for ext in pipeline.config.supported_doc_extensions}
        self._timers: dict[Path, threading.Timer] = {}
        self._lock = threading.Lock()

    def _is_supported(self, path: Path) -> bool:
        ext = path.suffix.lower()
        return (ext in self.image_exts or ext in self.doc_exts) and not path.name.startswith(".")

    def _schedule(self, path: Path, action: str) -> None:
        resolved = path.resolve()
        with self._lock:
            existing = self._timers.pop(resolved, None)
            if existing is not None:
                existing.cancel()

            timer = threading.Timer(self.debounce_seconds, self._run_action, args=(resolved, action))
            timer.daemon = True
            self._timers[resolved] = timer
            timer.start()

    def _run_action(self, path: Path, action: str) -> None:
        with self._lock:
            self._timers.pop(path, None)

        try:
            if action == "delete":
                self.pipeline.handle_deleted_file(path)
                return

            if not path.exists() or path.stat().st_size == 0:
                return

            for attempt in range(3):
                try:
                    if path.suffix.lower() in self.doc_exts:
                        self.pipeline.process_document(path)
                    else:
                        self.pipeline.process_file(path)
                    return
                except ValueError:
                    if attempt == 2:
                        raise
                    time.sleep(0.35)
        except Exception as exc:
            logger.exception("Error processing %s (%s)", path, action)
            event_bus.publish("error", f"[ERROR] {path.name}: {exc}", {"file_name": path.name})

    def on_created(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if self._is_supported(path):
            self._schedule(path, "upsert")

    def on_modified(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if self._is_supported(path):
            self._schedule(path, "upsert")

    def on_deleted(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        path = Path(str(event.src_path))
        if self._is_supported(path):
            self._schedule(path, "delete")

    def on_moved(self, event: FileSystemEvent) -> None:
        if event.is_directory:
            return
        src = Path(str(event.src_path))
        dest = Path(str(event.dest_path))
        if self._is_supported(src):
            self._schedule(src, "delete")
        if self._is_supported(dest):
            self._schedule(dest, "upsert")

    def cancel_all(self) -> None:
        with self._lock:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()


def ingest_existing_files(pipeline: VisualDiffPipeline) -> None:
    """Process any image, PDF, or PPTX files already present in the watched folder."""
    watch_dir = pipeline.config.watch_dir
    image_exts = {ext.lower() for ext in pipeline.config.supported_extensions}
    doc_exts = {ext.lower() for ext in pipeline.config.supported_doc_extensions}
    files = sorted(
        p for p in watch_dir.rglob("*") if p.is_file() and (p.suffix.lower() in image_exts or p.suffix.lower() in doc_exts)
    )
    if not files:
        logger.info("No existing images/documents found in %s", watch_dir)
        return
    logger.info("Scanning %d existing file(s) in %s...", len(files), watch_dir)
    for file_path in files:
        if file_path.suffix.lower() in doc_exts:
            pipeline.process_document(file_path)
        else:
            pipeline.process_file(file_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Watch a folder of slides/PDFs/PPTXs and incrementally sync changes to Qdrant."
    )
    parser.add_argument("--watch-dir", type=Path, default=None, help="Directory to monitor (overrides WATCH_DIR).")
    parser.add_argument("--ingest-existing", action="store_true", help="Ingest existing files on startup before watching.")
    parser.add_argument("--debug-diffs", action="store_true", help="Save red-box ROI overlay images under .cache/debug_diffs/.")
    parser.add_argument("--search", type=str, default=None, help="Run a semantic search query against Qdrant and exit.")
    parser.add_argument("--limit", type=int, default=5, help="Max results returned by --search.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    config = Config()
    if args.watch_dir is not None:
        config.watch_dir = args.watch_dir
    config.ensure_directories()

    pipeline = VisualDiffPipeline(config=config, save_debug_overlays=args.debug_diffs)

    if args.search:
        hits = pipeline.vector_sync.search(args.search, limit=args.limit)
        print(f"\nTop {len(hits)} matches for: {args.search!r}\n")
        for idx, hit in enumerate(hits, start=1):
            payload = hit["payload"] or {}
            print(f"{idx}. score={hit['score']:.4f} | file={payload.get('file_name')} | bbox_id={payload.get('bbox_id')}")
            print(f"   text: {payload.get('text')}\n")
        return

    if args.ingest_existing:
        ingest_existing_files(pipeline)

    handler = DebouncedSlideHandler(pipeline=pipeline, debounce_seconds=config.debounce_seconds)
    observer = Observer()
    observer.schedule(handler, str(config.watch_dir), recursive=True)
    observer.start()

    logger.info(
        "Watching '%s' (images + PDF + PPTX, debounce=%.1fs, qdrant=%s)",
        config.watch_dir,
        config.debounce_seconds,
        config.qdrant_mode,
    )
    logger.info("Drop or edit files in '%s'. Press Ctrl+C to stop.", config.watch_dir)

    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        logger.info("Shutting down watcher...")
    finally:
        handler.cancel_all()
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()
