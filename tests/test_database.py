"""Unit tests for SQLite AppDatabase (versioning, analytics, chat, settings)."""

from __future__ import annotations

from pathlib import Path

from src.database import AppDatabase


def test_document_versioning_and_analytics(tmp_path: Path) -> None:
    db = AppDatabase(db_path=tmp_path / "test.db")

    r1 = db.record_sync_event(
        file_name="deck.png",
        event_type="new_file",
        upserted=4,
        chunk_count=4,
        ocr_ms=5000.0,
    )
    assert r1["version"] == 1

    r2 = db.record_sync_event(
        file_name="deck.png",
        event_type="changed",
        ssim_score=0.989,
        rois_count=1,
        changed_area_pct=1.6,
        upserted=1,
        deleted_stale=1,
        chunk_count=4,
        ocr_ms=600.0,
        baseline_ocr_ms=7200.0,
    )
    assert r2["version"] == 2
    assert r2["est_ocr_saved_ms"] == 6600.0

    r3 = db.record_sync_event(
        file_name="deck.png",
        event_type="unchanged",
        ssim_score=1.0,
        ocr_ms=0.0,
        baseline_ocr_ms=7200.0,
    )
    assert r3["version"] == 2

    doc = db.get_document("deck.png")
    assert doc is not None
    assert doc["current_version"] == 2
    assert doc["total_edits"] == 1
    assert doc["total_skips"] == 1
    assert doc["total_ocr_ms_saved"] == 13800.0

    stats = db.get_analytics()
    assert stats["documents_count"] == 1
    assert stats["total_events"] == 3
    assert stats["total_edits"] == 1
    assert stats["total_skips"] == 1

    db.delete_document("deck.png")
    assert db.get_document("deck.png") is None
    assert db.list_history("deck.png") == []


def test_chat_history_and_settings_persistence(tmp_path: Path) -> None:
    db = AppDatabase(db_path=tmp_path / "test_chat.db")

    msg = db.add_chat_message(
        question="What is the latency?",
        answer="120ms [slide_01.png]",
        provider="extractive-local",
        file_filter="slide_01.png",
        sources=[{"score": 0.92, "payload": {"file_name": "slide_01.png", "bbox_id": "r_1"}}],
    )
    assert msg["id"] > 0

    history = db.list_chat_history()
    assert len(history) == 1
    assert history[0]["sources"][0]["payload"]["file_name"] == "slide_01.png"

    db.clear_chat_history()
    assert db.list_chat_history() == []

    db.set_setting("ssim_threshold", "0.995")
    db.set_setting("llm_provider", "gemini")
    assert db.get_all_settings() == {"ssim_threshold": "0.995", "llm_provider": "gemini"}
