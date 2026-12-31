"""Benchmark: Full Re-index Baseline vs. Visual Diff Pipeline on a 10-slide deck.

Generates 10 synthetic presentation slides, applies single-region edits (plus one
minor-noise save), and logs OCR time, embedding time, chunks embedded, and
estimated API token/cost savings (using text-embedding-3-small pricing as a
reference rate even when running free local embeddings).

Usage:
    python benchmark.py
    python benchmark.py --edited-slides 2 --qdrant-mode docker
    python benchmark.py --edited-slides 10 --qdrant-mode memory
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from src.config import Config
from src.diff_engine import compute_ssim_diff, load_image, save_diff_debug_image
from src.ocr_extractor import OCRExtractor
from src.pipeline import VisualDiffPipeline
from src.vector_sync import SentenceTransformerEmbedder, VectorSync

SLIDE_TOPICS = [
    ("Slide 1: Project Overview", "Automated visual diffing avoids redundant OCR and embedding work."),
    ("Slide 2: Architecture", "Watchdog captures saves, OpenCV computes SSIM, EasyOCR reads crops."),
    ("Slide 3: Debouncing", "OS save events burst rapidly; a 1-second debounce waits for completion."),
    ("Slide 4: SSIM Thresholding", "Scores above 0.98 ignore compression artifacts and minor formatting."),
    ("Slide 5: Contour Merging", "Nearby word diffs merge into clean paragraph bounding boxes."),
    ("Slide 6: Selective OCR", "Only padded changed regions are passed to EasyOCR for extraction."),
    ("Slide 7: Deterministic IDs", "UUIDv5 hashes map filename and region ID to stable Qdrant points."),
    ("Slide 8: Incremental Sync", "Changed chunks upsert in place while untouched points stay frozen."),
    ("Slide 9: Evaluation", "Track OCR time, chunks embedded, and estimated token savings."),
    ("Slide 10: Roadmap", "Next steps include PDF page rendering and multi-column layout hints."),
]

# Reference API pricing for estimating hypothetical cloud embedding cost savings.
REFERENCE_API_PRICE_PER_1M_TOKENS = 0.02  # OpenAI text-embedding-3-small ($ / 1M tokens)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4)) if text.strip() else 0


def _render_slide(title: str, body: str, footer_note: str, output_path: Path) -> None:
    width, height = 1280, 720
    img = Image.new("RGB", (width, height), color=(248, 250, 252))
    draw = ImageDraw.Draw(img)

    # Header bar
    draw.rectangle([0, 0, width, 110], fill=(30, 41, 59))
    title_font = _load_font(40)
    body_font = _load_font(28)
    small_font = _load_font(22)

    draw.text((60, 32), title, fill=(255, 255, 255), font=title_font)

    # Static upper content block
    draw.text((60, 170), "Key Engineering Concept", fill=(15, 23, 42), font=body_font)
    draw.text((60, 225), body, fill=(51, 65, 85), font=small_font)

    draw.text((60, 300), "Operational Guarantee", fill=(15, 23, 42), font=body_font)
    draw.text(
        (60, 355),
        "Unchanged sections on the slide preserve their original Qdrant vectors.",
        fill=(51, 65, 85),
        font=small_font,
    )

    # Editable lower region (single-region edit target)
    draw.rectangle([50, 470, 1220, 620], outline=(203, 213, 225), width=2, fill=(255, 255, 255))
    draw.text((75, 500), "Status Note:", fill=(15, 23, 42), font=body_font)
    draw.text((75, 548), footer_note, fill=(37, 99, 235), font=small_font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path)


def generate_deck(base_dir: Path, edited_slides: int) -> tuple[list[Path], list[Path]]:
    """Create v1 and v2 versions of the 10-slide benchmark deck."""
    v1_dir = base_dir / "v1"
    v2_dir = base_dir / "v2"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    v1_dir.mkdir(parents=True, exist_ok=True)
    v2_dir.mkdir(parents=True, exist_ok=True)

    v1_paths: list[Path] = []
    v2_paths: list[Path] = []

    for idx, (title, body) in enumerate(SLIDE_TOPICS, start=1):
        name = f"slide_{idx:02d}.png"
        p1 = v1_dir / name
        p2 = v2_dir / name

        _render_slide(
            title=title,
            body=body,
            footer_note="Draft v1: Target latency is under 500ms per updated slide.",
            output_path=p1,
        )

        if idx <= edited_slides:
            # Single-region edit in the bottom status box only.
            _render_slide(
                title=title,
                body=body,
                footer_note=f"Approved v2: Slide {idx} updated latency target to 120ms.",
                output_path=p2,
            )
        else:
            # Identical slide (unchanged).
            shutil.copy2(p1, p2)

        v1_paths.append(p1)
        v2_paths.append(p2)

    return v1_paths, v2_paths


def run_benchmark(edited_slides: int, qdrant_mode: str, assets_dir: Path) -> dict:
    config = Config()
    config.qdrant_mode = qdrant_mode
    config.qdrant_collection = "visual_diff_benchmark"
    config.watch_dir = assets_dir / "live_watch"
    config.snapshot_dir = assets_dir / "snapshots"
    config.ensure_directories()

    print(f"Generating 10-slide synthetic deck ({edited_slides} slide(s) with single-region edit)...")
    v1_paths, v2_paths = generate_deck(assets_dir, edited_slides=edited_slides)

    # Warm up EasyOCR + Embedder once so model load time does not skew benchmark timings.
    print("Loading EasyOCR and embedding model (one-time warmup)...")
    ocr = OCRExtractor(languages=config.ocr_languages, gpu=config.ocr_gpu, min_confidence=config.ocr_min_confidence)
    embedder = SentenceTransformerEmbedder(model_name=config.embedding_model, dimension=config.embedding_dim)
    _ = ocr.reader
    _ = embedder.model

    # Seed baseline deck (v1) into a fresh Qdrant collection for the diff pipeline.
    vector_sync_diff = VectorSync(
        collection_name=config.qdrant_collection,
        mode=qdrant_mode,
        url=config.qdrant_url,
        api_key=config.qdrant_api_key,
        local_path=config.qdrant_local_path,
        embedder=embedder,
    )
    # Reset collection cleanly if reusing Docker Qdrant.
    if vector_sync_diff.client.collection_exists(config.qdrant_collection):
        vector_sync_diff.client.delete_collection(config.qdrant_collection)
    vector_sync_diff._ensure_collection()

    pipeline = VisualDiffPipeline(
        config=config,
        ocr=ocr,
        vector_sync=vector_sync_diff,
        save_debug_overlays=True,
    )

    print("Seeding v1 baseline snapshots into pipeline...")
    for p1 in v1_paths:
        target = config.watch_dir / p1.name
        shutil.copy2(p1, target)
        pipeline.process_file(target)

    # 1) Full Re-index Baseline on v2 (all 10 slides OCR'd & embedded)
    print("\nRunning Full Re-index Baseline on all 10 v2 slides...")
    baseline_ocr_ms = 0.0
    baseline_embed_ms = 0.0
    baseline_chunks = 0
    baseline_tokens = 0

    for p2 in v2_paths:
        img = load_image(p2)
        t0 = time.perf_counter()
        chunks = ocr.extract_full_image(file_name=p2.name, image_bgr=img)
        baseline_ocr_ms += (time.perf_counter() - t0) * 1000.0

        texts = [c.text for c in chunks]
        baseline_chunks += len(texts)
        baseline_tokens += sum(_estimate_tokens(t) for t in texts)

        t1 = time.perf_counter()
        if texts:
            embedder.embed(texts)
        baseline_embed_ms += (time.perf_counter() - t1) * 1000.0

    # 2) Visual Diff Pipeline on v2 (SSIM -> cropped ROI OCR -> incremental Qdrant sync)
    print("Running Visual Diff Pipeline on all 10 v2 slides...")
    diff_stage_ms = 0.0
    diff_ocr_ms = 0.0
    diff_sync_ms = 0.0
    diff_chunks_embedded = 0
    diff_tokens = 0
    changed_slides_detected = 0

    for p2 in v2_paths:
        target = config.watch_dir / p2.name
        shutil.copy2(p2, target)
        old_img = load_image(config.snapshot_dir / p2.name)
        new_img = load_image(target)

        # Save an illustrative debug overlay for the first edited slide.
        if p2.name == "slide_01.png" and edited_slides >= 1:
            preview = compute_ssim_diff(
                old_img,
                new_img,
                ssim_threshold=config.ssim_threshold,
                diff_binary_threshold=config.diff_binary_threshold,
                min_contour_area=config.min_contour_area,
                merge_padding_x=config.merge_padding_x,
                merge_padding_y=config.merge_padding_y,
            )
            if preview.boxes:
                save_diff_debug_image(
                    new_img,
                    preview.boxes,
                    assets_dir / "debug_slide_01_diff.png",
                    padding=config.crop_padding,
                )

        report = pipeline.process_file(target)
        diff_stage_ms += report.diff_ms
        diff_ocr_ms += report.ocr_ms
        diff_sync_ms += report.sync_ms
        diff_chunks_embedded += report.sync_result.embedded_count
        if report.status == "changed":
            changed_slides_detected += 1
            diff_tokens += max(1, round(report.extracted_chars / 4)) if report.extracted_chars > 0 else 0

    baseline_total_ms = baseline_ocr_ms + baseline_embed_ms
    diff_total_ms = diff_stage_ms + diff_ocr_ms + diff_sync_ms

    ocr_speedup_pct = ((baseline_ocr_ms - diff_ocr_ms) / baseline_ocr_ms * 100.0) if baseline_ocr_ms > 0 else 0.0
    total_speedup_pct = ((baseline_total_ms - diff_total_ms) / baseline_total_ms * 100.0) if baseline_total_ms > 0 else 0.0
    token_savings_pct = ((baseline_tokens - diff_tokens) / baseline_tokens * 100.0) if baseline_tokens > 0 else 0.0
    chunk_savings_pct = ((baseline_chunks - diff_chunks_embedded) / baseline_chunks * 100.0) if baseline_chunks > 0 else 0.0

    baseline_api_cost = baseline_tokens / 1_000_000 * REFERENCE_API_PRICE_PER_1M_TOKENS
    diff_api_cost = diff_tokens / 1_000_000 * REFERENCE_API_PRICE_PER_1M_TOKENS

    results = {
        "slides_total": len(v2_paths),
        "slides_edited": edited_slides,
        "slides_detected_changed": changed_slides_detected,
        "baseline": {
            "ocr_ms": round(baseline_ocr_ms, 2),
            "embed_ms": round(baseline_embed_ms, 2),
            "total_ms": round(baseline_total_ms, 2),
            "chunks_embedded": baseline_chunks,
            "estimated_tokens": baseline_tokens,
            "estimated_api_cost_usd": round(baseline_api_cost, 6),
        },
        "visual_diff": {
            "diff_ms": round(diff_stage_ms, 2),
            "ocr_ms": round(diff_ocr_ms, 2),
            "sync_ms": round(diff_sync_ms, 2),
            "total_ms": round(diff_total_ms, 2),
            "chunks_embedded": diff_chunks_embedded,
            "estimated_tokens": diff_tokens,
            "estimated_api_cost_usd": round(diff_api_cost, 6),
        },
        "savings": {
            "ocr_time_reduction_pct": round(ocr_speedup_pct, 1),
            "total_time_reduction_pct": round(total_speedup_pct, 1),
            "chunk_reduction_pct": round(chunk_savings_pct, 1),
            "token_reduction_pct": round(token_savings_pct, 1),
        },
    }

    print("\n" + "=" * 72)
    print(f"BENCHMARK SUMMARY — 10-Slide Deck ({edited_slides} slide(s) edited, 1 region each)")
    print("=" * 72)
    print("| Metric | Full Re-index Baseline | Visual Diff Pipeline | Savings |")
    print("| :--- | ---: | ---: | ---: |")
    print(
        f"| OCR Time | {baseline_ocr_ms:.1f} ms | {diff_ocr_ms:.1f} ms | "
        f"{ocr_speedup_pct:.1f}% faster |"
    )
    print(
        f"| Total Pipeline Time | {baseline_total_ms:.1f} ms | {diff_total_ms:.1f} ms | "
        f"{total_speedup_pct:.1f}% faster |"
    )
    print(
        f"| Chunks Embedded | {baseline_chunks} | {diff_chunks_embedded} | "
        f"{chunk_savings_pct:.1f}% fewer |"
    )
    print(
        f"| Est. Tokens Embedded | {baseline_tokens} | {diff_tokens} | "
        f"{token_savings_pct:.1f}% fewer |"
    )
    print(
        f"| Est. API Cost (@ $0.02/1M) | ${baseline_api_cost:.6f} | ${diff_api_cost:.6f} | "
        f"{token_savings_pct:.1f}% lower |"
    )
    print("=" * 72)

    out_json = Path("benchmark_results.json")
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved raw results to {out_json}")
    if (assets_dir / "debug_slide_01_diff.png").exists():
        print(f"Saved ROI bounding-box preview to {assets_dir / 'debug_slide_01_diff.png'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark full re-index vs visual-diff incremental sync.")
    parser.add_argument("--edited-slides", type=int, default=2, choices=range(1, 11), help="Number of slides edited (1-10).")
    parser.add_argument(
        "--qdrant-mode",
        choices=("docker", "local", "memory"),
        default="memory",
        help="Qdrant backend for benchmark runs (default: memory so no external service is required).",
    )
    parser.add_argument("--assets-dir", type=Path, default=Path("benchmark_assets"), help="Folder for generated test slides.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    run_benchmark(edited_slides=args.edited_slides, qdrant_mode=args.qdrant_mode, assets_dir=args.assets_dir)


if __name__ == "__main__":
    main()
