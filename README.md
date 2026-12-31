---
title: Visual Diff Sync
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.8.0
app_file: hf_app.py
pinned: false
short_description: Incremental vision RAG with OpenCV SSIM, EasyOCR & Qdrant
---

# visual-diff-sync

An **incremental, vision-based RAG indexing pipeline** for slide decks and document screenshots.

Instead of re-running OCR and re-embedding an entire page on every small edit, `visual-diff-sync`:
1. Watches a directory for file saves with a **1-second debounce**.
2. Compares the saved image against its cached snapshot using **OpenCV + SSIM**.
3. Skips minor compression/formatting noise (`SSIM >= 0.999` fast-path + local diff-map contour filtering with `DIFF_BINARY_THRESHOLD` / `MIN_CONTOUR_AREA`).
4. Merges changed pixel contours into clean paragraph bounding boxes (**ROIs**).
5. Runs **EasyOCR** only on those padded cropped regions.
6. Embeds only changed chunks locally with **`BAAI/bge-small-en-v1.5`** and incrementally upserts/deletes only those deterministic point IDs in **Qdrant (Docker)**.

---

## System Flow

```text
[watched_docs/]
   │ (file modified / created)
   ▼
[watchdog] ──► Wait 1.0s for write to finish (debounce)
   │
   ▼
[OpenCV + SSIM] ──► Compare snapshot vs. new image
   │
   ├── SSIM >= 0.999 (or no contour >= min area)? ──► Ignore (unchanged / minor noise)
   │
   ▼ (meaningful change detected)
[Contour Merge & Crop] ──► Extract padded ROI bounding boxes
   │
   ▼
[EasyOCR] ──► Convert changed regions only to text
   │
   ▼
[Qdrant (Docker)] ──► Delete stale overlapping IDs ──► Embed & upsert changed chunks
```

---

## Folder Structure

```text
visual-diff-sync/
├── watched_docs/          # Drop slides / doc screenshots here
├── .cache/
│   └── snapshots/         # Previous image versions for SSIM comparison
├── src/
│   ├── config.py          # Environment-driven configuration
│   ├── diff_engine.py     # OpenCV SSIM + contour merging + ROI cropping
│   ├── ocr_extractor.py   # Lazy-loading EasyOCR on padded crops
│   ├── vector_sync.py     # Qdrant deterministic upsert/delete + embedder
│   ├── pipeline.py        # End-to-end orchestration + timing telemetry
│   └── watcher.py         # watchdog + 1s debounce + CLI search
├── tests/
│   └── test_diff_engine.py
├── benchmark.py           # 10-slide Full Re-index vs. Visual Diff comparison
├── docker-compose.yml     # Qdrant server with persistent volume
├── requirements.txt
└── .env.example
```

---

## Quickstart

### 1. Start Qdrant with Docker

```powershell
docker compose up -d
```

Qdrant REST API runs at `http://localhost:6333` and the Web Dashboard is available at `http://localhost:6333/dashboard`.

### 2. Set up Python Environment

> **Note:** If you are on Python 3.14 and `torch` / `easyocr` wheels are not yet available for your platform, create the virtual environment with **Python 3.11 or 3.12**.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

### 3. Run the Live Interactive Web Demo (Recommended for Interviews)

```powershell
python app.py
```

Open **`http://localhost:8000`** in your browser. It automatically connects to Docker Qdrant if running, or falls back to in-memory Qdrant for instant demos.

### 4. Run the Folder Watcher

```powershell
python -m src.watcher --ingest-existing --debug-diffs
```

- Drop or edit any `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, or `.tiff` inside `watched_docs/`.
- `--debug-diffs` saves red-box ROI preview images under `.cache/debug_diffs/`.

### 5. Query Indexed Chunks

```powershell
python -m src.watcher --search "latency target"
```

---

## Qdrant Payload Schema

Every chunk uses a deterministic **UUIDv5** point ID derived from `file_name::bbox_id`:

```json
{
  "file_name": "slide_01.png",
  "bbox_id": "r_32_448_1184_192",
  "bbox": { "x": 38, "y": 458, "w": 1194, "h": 174 },
  "image_width": 1280,
  "image_height": 720,
  "text": "Status Note: Approved v2: Slide 1 updated latency target to 120ms.",
  "confidence": 0.9621,
  "content_hash": "a1b2c3d4e5f60718",
  "timestamp": "2026-12-31T15:00:00+00:00",
  "is_full_page": false
}
```

Unchanged regions on the same slide are never re-embedded or overwritten.

---

## Benchmark (Resume & Portfolio Metrics)

Run the built-in 10-slide benchmark comparing **Full Re-index Baseline** vs. **Visual Diff Pipeline**:

```powershell
# Uses in-memory Qdrant by default so it works even before Docker starts
python benchmark.py --edited-slides 2

# Or benchmark directly against Docker Qdrant
python benchmark.py --edited-slides 2 --qdrant-mode docker
```

The script logs a Markdown table comparing:
- **OCR Time** (full page vs. cropped ROIs)
- **Total Pipeline Time**
- **Chunks Embedded**
- **Estimated Tokens Embedded & Reference API Cost Savings** (calculated against `$0.02 / 1M tokens` while running free locally)

Raw results are written to `benchmark_results.json`, and an annotated diff preview is saved to `benchmark_assets/debug_slide_01_diff.png`.

Measured on a **10-slide 1280×720 deck** where **2 slides** had a single-region edit (1.6% slide area each, 1 merged ROI box per edited slide):

| Metric | Full Re-index Baseline | Visual Diff Pipeline | Savings |
| :--- | ---: | ---: | ---: |
| OCR Time | 71,991.2 ms | 1,311.3 ms | **98.2% faster** |
| Total Pipeline Time | 72,519.0 ms | 3,861.8 ms | **94.7% faster** |
| Chunks Embedded | 10 | 2 | **80.0% fewer** |
| Est. Tokens Embedded | 692 | 26 | **96.2% fewer** |
| Est. API Cost (@ $0.02/1M) | $0.000014 | $0.000001 | **96.2% lower** |

---

## Design Details

- **Why `SSIM_THRESHOLD=0.999` Instead of `0.98`:** A real-world benchmark run revealed that changing one full sentence on a spacious 1280×720 slide leaves global mean SSIM at **`0.9890`**—so a naive `0.98` global cutoff skips real edits. Keeping the global fast-path tight (`0.999`) and filtering minor compression noise locally via `DIFF_BINARY_THRESHOLD=35` + `MIN_CONTOUR_AREA=120` catches single-line edits reliably.
- **Contour Merging:** Nearby modified word boxes are iteratively unioned using `MERGE_PADDING_X` and `MERGE_PADDING_Y` so an edited sentence becomes one clean paragraph box rather than many tiny crops.
- **Swapping Embedding Providers:** `VectorSync` accepts any object implementing the `Embedder` protocol (`dimension: int` + `embed(texts: list[str]) -> list[list[float]]`), making it straightforward to swap `BAAI/bge-small-en-v1.5` for OpenAI or Gemini embeddings later.
- **Stale Overlap Cleanup:** If a modified region's bounding box shifts slightly between saves, existing non-full-page points for the same file with `IoU >= 0.35` are removed before upserting the replacement chunk.
