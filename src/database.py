"""Lightweight SQLite persistence layer for documents, sync history, chat, and settings."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Conservative baseline full-page CPU EasyOCR estimate used when computing
# real cumulative time saved per skipped/cropped incremental sync event.
DEFAULT_FULL_PAGE_OCR_BASELINE_MS = 7200.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class AppDatabase:
    """Thread-safe SQLite store backing the visual-diff-sync web application."""

    def __init__(self, db_path: Path = Path(".cache/app_state.db")) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    file_name TEXT PRIMARY KEY,
                    doc_type TEXT NOT NULL DEFAULT 'image',
                    current_version INTEGER NOT NULL DEFAULT 1,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    last_status TEXT NOT NULL DEFAULT 'new_file',
                    last_ssim REAL NOT NULL DEFAULT 0.0,
                    last_changed_area_pct REAL NOT NULL DEFAULT 0.0,
                    total_edits INTEGER NOT NULL DEFAULT 0,
                    total_skips INTEGER NOT NULL DEFAULT 0,
                    total_ocr_ms_saved REAL NOT NULL DEFAULT 0.0,
                    preview_path TEXT,
                    diff_path TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    file_name TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    ssim_score REAL NOT NULL DEFAULT 0.0,
                    shift_x INTEGER NOT NULL DEFAULT 0,
                    shift_y INTEGER NOT NULL DEFAULT 0,
                    rois_count INTEGER NOT NULL DEFAULT 0,
                    changed_area_pct REAL NOT NULL DEFAULT 0.0,
                    upserted INTEGER NOT NULL DEFAULT 0,
                    deleted_stale INTEGER NOT NULL DEFAULT 0,
                    ocr_ms REAL NOT NULL DEFAULT 0.0,
                    diff_ms REAL NOT NULL DEFAULT 0.0,
                    sync_ms REAL NOT NULL DEFAULT 0.0,
                    total_ms REAL NOT NULL DEFAULT 0.0,
                    est_ocr_saved_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    file_filter TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.commit()

    def record_sync_event(
        self,
        *,
        file_name: str,
        doc_type: str = "image",
        event_type: str,
        ssim_score: float = 0.0,
        shift_detected: tuple[int, int] | list[int] = (0, 0),
        rois_count: int = 0,
        changed_area_pct: float = 0.0,
        upserted: int = 0,
        deleted_stale: int = 0,
        chunk_count: int | None = None,
        ocr_ms: float = 0.0,
        diff_ms: float = 0.0,
        sync_ms: float = 0.0,
        total_ms: float = 0.0,
        preview_path: str | None = None,
        diff_path: str | None = None,
        baseline_ocr_ms: float = DEFAULT_FULL_PAGE_OCR_BASELINE_MS,
    ) -> dict[str, Any]:
        now = _utc_now()
        shift_x = int(shift_detected[0]) if len(shift_detected) > 0 else 0
        shift_y = int(shift_detected[1]) if len(shift_detected) > 1 else 0

        if event_type in {"changed", "unchanged"}:
            est_saved = max(0.0, baseline_ocr_ms - ocr_ms)
        else:
            est_saved = 0.0

        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE file_name = ?",
                (file_name,),
            ).fetchone()

            if row is None:
                version = 1
                total_edits = 1 if event_type == "changed" else 0
                total_skips = 1 if event_type == "unchanged" else 0
                final_chunks = chunk_count if chunk_count is not None else max(0, upserted)
                conn.execute(
                    """
                    INSERT INTO documents (
                        file_name, doc_type, current_version, chunk_count, last_status,
                        last_ssim, last_changed_area_pct, total_edits, total_skips,
                        total_ocr_ms_saved, preview_path, diff_path, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        file_name,
                        doc_type,
                        version,
                        final_chunks,
                        event_type,
                        round(ssim_score, 4),
                        round(changed_area_pct, 2),
                        total_edits,
                        total_skips,
                        round(est_saved, 1),
                        preview_path,
                        diff_path,
                        now,
                        now,
                    ),
                )
            else:
                version = int(row["current_version"]) + (1 if event_type == "changed" else 0)
                total_edits = int(row["total_edits"]) + (1 if event_type == "changed" else 0)
                total_skips = int(row["total_skips"]) + (1 if event_type == "unchanged" else 0)
                total_saved = float(row["total_ocr_ms_saved"]) + est_saved
                final_chunks = chunk_count if chunk_count is not None else int(row["chunk_count"])
                conn.execute(
                    """
                    UPDATE documents
                    SET current_version = ?, chunk_count = ?, last_status = ?,
                        last_ssim = ?, last_changed_area_pct = ?, total_edits = ?,
                        total_skips = ?, total_ocr_ms_saved = ?,
                        preview_path = COALESCE(?, preview_path),
                        diff_path = COALESCE(?, diff_path),
                        updated_at = ?
                    WHERE file_name = ?
                    """,
                    (
                        version,
                        final_chunks,
                        event_type,
                        round(ssim_score, 4),
                        round(changed_area_pct, 2),
                        total_edits,
                        total_skips,
                        round(total_saved, 1),
                        preview_path,
                        diff_path,
                        now,
                        file_name,
                    ),
                )

            cur = conn.execute(
                """
                INSERT INTO sync_history (
                    file_name, version, event_type, ssim_score, shift_x, shift_y,
                    rois_count, changed_area_pct, upserted, deleted_stale,
                    ocr_ms, diff_ms, sync_ms, total_ms, est_ocr_saved_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_name,
                    version,
                    event_type,
                    round(ssim_score, 4),
                    shift_x,
                    shift_y,
                    rois_count,
                    round(changed_area_pct, 2),
                    upserted,
                    deleted_stale,
                    round(ocr_ms, 1),
                    round(diff_ms, 1),
                    round(sync_ms, 1),
                    round(total_ms, 1),
                    round(est_saved, 1),
                    now,
                ),
            )
            conn.commit()
            return {"history_id": int(cur.lastrowid), "version": version, "est_ocr_saved_ms": round(est_saved, 1)}

    def list_documents(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM documents ORDER BY updated_at DESC").fetchall()
            return [dict(r) for r in rows]

    def get_document(self, file_name: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE file_name = ?", (file_name,)).fetchone()
            return dict(row) if row else None

    def delete_document(self, file_name: str) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM documents WHERE file_name = ?", (file_name,))
            conn.execute("DELETE FROM sync_history WHERE file_name = ?", (file_name,))
            conn.commit()

    def list_history(self, file_name: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if file_name:
                rows = conn.execute(
                    "SELECT * FROM sync_history WHERE file_name = ? ORDER BY id DESC LIMIT ?",
                    (file_name, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sync_history ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_analytics(self) -> dict[str, Any]:
        with self._lock, self._connect() as conn:
            doc_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS documents_count,
                    COALESCE(SUM(chunk_count), 0) AS total_doc_chunks,
                    COALESCE(SUM(total_edits), 0) AS total_edits,
                    COALESCE(SUM(total_skips), 0) AS total_skips,
                    COALESCE(SUM(total_ocr_ms_saved), 0.0) AS total_ocr_ms_saved
                FROM documents
                """
            ).fetchone()
            hist_stats = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_events,
                    COALESCE(AVG(CASE WHEN event_type IN ('changed','unchanged') THEN ssim_score END), 0.0) AS avg_ssim,
                    COALESCE(AVG(CASE WHEN event_type = 'changed' THEN ocr_ms END), 0.0) AS avg_roi_ocr_ms,
                    COALESCE(SUM(upserted), 0) AS total_upserted,
                    COALESCE(SUM(deleted_stale), 0) AS total_deleted_stale
                FROM sync_history
                """
            ).fetchone()
            chat_count = conn.execute("SELECT COUNT(*) AS cnt FROM chat_history").fetchone()["cnt"]

            return {
                "documents_count": int(doc_stats["documents_count"]),
                "total_edits": int(doc_stats["total_edits"]),
                "total_skips": int(doc_stats["total_skips"]),
                "total_ocr_ms_saved": round(float(doc_stats["total_ocr_ms_saved"]), 1),
                "total_events": int(hist_stats["total_events"]),
                "avg_ssim": round(float(hist_stats["avg_ssim"]), 4),
                "avg_roi_ocr_ms": round(float(hist_stats["avg_roi_ocr_ms"]), 1),
                "total_upserted": int(hist_stats["total_upserted"]),
                "total_deleted_stale": int(hist_stats["total_deleted_stale"]),
                "chat_messages": int(chat_count),
            }

    def add_chat_message(
        self,
        *,
        question: str,
        answer: str,
        provider: str,
        file_filter: str | None,
        sources: list[dict[str, Any]],
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO chat_history (question, answer, provider, file_filter, sources_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (question, answer, provider, file_filter, json.dumps(sources), now),
            )
            conn.commit()
            return {
                "id": int(cur.lastrowid),
                "question": question,
                "answer": answer,
                "provider": provider,
                "file_filter": file_filter,
                "sources": sources,
                "created_at": now,
            }

    def list_chat_history(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_history ORDER BY id ASC LIMIT ?",
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                try:
                    item["sources"] = json.loads(item.pop("sources_json", "[]"))
                except json.JSONDecodeError:
                    item["sources"] = []
                out.append(item)
            return out

    def clear_chat_history(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chat_history")
            conn.commit()

    def set_setting(self, key: str, value: str) -> None:
        now = _utc_now()
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )
            conn.commit()

    def get_all_settings(self) -> dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
            return {r["key"]: r["value"] for r in rows}

    def clear_all_data(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                DELETE FROM sync_history;
                DELETE FROM documents;
                DELETE FROM chat_history;
                """
            )
            conn.commit()
