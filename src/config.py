"""Centralized configuration loaded from environment variables / .env."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name)
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass(slots=True)
class Config:
    # Qdrant
    qdrant_mode: str = field(default_factory=lambda: os.getenv("QDRANT_MODE", "docker").strip().lower())
    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333").strip())
    qdrant_api_key: str | None = field(
        default_factory=lambda: os.getenv("QDRANT_API_KEY", "").strip() or None
    )
    qdrant_collection: str = field(
        default_factory=lambda: os.getenv("QDRANT_COLLECTION", "visual_diff_chunks").strip()
    )
    qdrant_local_path: Path = field(
        default_factory=lambda: Path(os.getenv("QDRANT_LOCAL_PATH", ".cache/qdrant_local"))
    )

    # Embeddings
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5").strip()
    )
    embedding_dim: int = field(default_factory=lambda: int(os.getenv("EMBEDDING_DIM", "384")))

    # Watcher & snapshots
    watch_dir: Path = field(default_factory=lambda: Path(os.getenv("WATCH_DIR", "watched_docs")))
    snapshot_dir: Path = field(default_factory=lambda: Path(os.getenv("SNAPSHOT_DIR", ".cache/snapshots")))
    rendered_dir: Path = field(default_factory=lambda: Path(os.getenv("RENDERED_DIR", ".cache/rendered_pages")))
    debounce_seconds: float = field(default_factory=lambda: float(os.getenv("DEBOUNCE_SECONDS", "1.0")))
    supported_extensions: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tiff")
    supported_doc_extensions: tuple[str, ...] = (".pdf", ".pptx")
    pdf_render_dpi: int = field(default_factory=lambda: int(os.getenv("PDF_RENDER_DPI", "144")))

    # Visual diffing (SSIM) + smarter noise filter + shift-tolerant alignment
    ssim_threshold: float = field(default_factory=lambda: float(os.getenv("SSIM_THRESHOLD", "0.999")))
    diff_binary_threshold: int = field(default_factory=lambda: int(os.getenv("DIFF_BINARY_THRESHOLD", "35")))
    min_contour_area: int = field(default_factory=lambda: int(os.getenv("MIN_CONTOUR_AREA", "120")))
    merge_padding_x: int = field(default_factory=lambda: int(os.getenv("MERGE_PADDING_X", "28")))
    merge_padding_y: int = field(default_factory=lambda: int(os.getenv("MERGE_PADDING_Y", "18")))
    crop_padding: int = field(default_factory=lambda: int(os.getenv("CROP_PADDING", "12")))
    gaussian_blur_kernel: int = field(default_factory=lambda: int(os.getenv("GAUSSIAN_BLUR_KERNEL", "5")))
    morph_open_kernel: int = field(default_factory=lambda: int(os.getenv("MORPH_OPEN_KERNEL", "3")))
    enable_shift_alignment: bool = field(default_factory=lambda: _get_bool("ENABLE_SHIFT_ALIGNMENT", True))

    # OCR & layout chunking
    ocr_languages: list[str] = field(default_factory=lambda: _get_list("OCR_LANGUAGES", ["en"]))
    ocr_gpu: bool = field(default_factory=lambda: _get_bool("OCR_GPU", False))
    ocr_min_confidence: float = field(default_factory=lambda: float(os.getenv("OCR_MIN_CONFIDENCE", "0.30")))
    enable_layout_chunking: bool = field(default_factory=lambda: _get_bool("ENABLE_LAYOUT_CHUNKING", True))

    # RAG Answer Layer (optional LLM providers; falls back to extractive grounded answer)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower())
    gemini_api_key: str | None = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", "").strip() or None)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash").strip())
    openai_api_key: str | None = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip() or None)
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip())
    ollama_url: str = field(default_factory=lambda: os.getenv("OLLAMA_URL", "http://localhost:11434").strip())
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2").strip())

    # Background queue / worker
    queue_backend: str = field(default_factory=lambda: os.getenv("QUEUE_BACKEND", "thread").strip().lower())
    redis_url: str = field(default_factory=lambda: os.getenv("REDIS_URL", "redis://localhost:6379/0").strip())
    worker_threads: int = field(default_factory=lambda: int(os.getenv("WORKER_THREADS", "2")))

    def ensure_directories(self) -> None:
        self.watch_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.rendered_dir.mkdir(parents=True, exist_ok=True)
        if self.qdrant_mode == "local":
            self.qdrant_local_path.mkdir(parents=True, exist_ok=True)
