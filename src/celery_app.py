"""Optional Celery worker definition for Redis-backed distributed deployments.

Start with:
    celery -A src.celery_app worker --loglevel=info
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path

from celery import Celery

from .config import Config
from .pipeline import VisualDiffPipeline

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
celery_app = Celery("visual_diff_sync", broker=REDIS_URL, backend=REDIS_URL)
celery_app.conf.update(task_serializer="json", result_serializer="json", accept_content=["json"])

_pipeline: VisualDiffPipeline | None = None


def _get_pipeline() -> VisualDiffPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = VisualDiffPipeline(config=Config())
    return _pipeline


@celery_app.task(name="visual_diff_sync.process_file")
def process_file_task(file_path: str) -> dict:
    """Process a single image or document through VisualDiffPipeline."""
    pipeline = _get_pipeline()
    report = pipeline.process_file(Path(file_path))
    data = asdict(report)
    return data
