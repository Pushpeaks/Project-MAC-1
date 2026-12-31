"""Document-to-image converter supporting PDF (PyMuPDF) and PPTX slides."""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

logger = logging.getLogger(__name__)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_pdf_to_images(pdf_path: Path, output_dir: Path, dpi: int = 144) -> list[Path]:
    """Render every page of ``pdf_path`` into PNG images using PyMuPDF."""
    import pymupdf

    doc_out = output_dir / pdf_path.stem
    doc_out.mkdir(parents=True, exist_ok=True)
    rendered: list[Path] = []
    zoom = dpi / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)

    with pymupdf.open(str(pdf_path)) as pdf:
        for idx, page in enumerate(pdf, start=1):
            pix = page.get_pixmap(matrix=matrix, alpha=False)
            out_path = doc_out / f"{pdf_path.stem}_page_{idx:02d}.png"
            pix.save(str(out_path))
            rendered.append(out_path)

    logger.info("Rendered %d PDF page(s) from '%s' to '%s'", len(rendered), pdf_path.name, doc_out)
    return rendered


def _render_pptx_with_libreoffice(pptx_path: Path, doc_out: Path, dpi: int) -> list[Path] | None:
    """Use LibreOffice headless -> PDF -> PyMuPDF if LibreOffice is available."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice:
        return None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        proc = subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(tmp_dir), str(pptx_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        pdf_candidate = tmp_dir / f"{pptx_path.stem}.pdf"
        if proc.returncode != 0 or not pdf_candidate.exists():
            logger.warning("LibreOffice PPTX conversion failed (%s); using Pillow fallback.", proc.stderr.strip())
            return None
        return render_pdf_to_images(pdf_candidate, doc_out.parent, dpi=dpi)


def _render_pptx_fallback_pillow(pptx_path: Path, doc_out: Path) -> list[Path]:
    """Render PPTX slide text/shapes cleanly via python-pptx + Pillow when LibreOffice is absent."""
    from pptx import Presentation

    prs = Presentation(str(pptx_path))
    slide_w = int(prs.slide_width) or 1
    slide_h = int(prs.slide_height) or 1
    canvas_w, canvas_h = 1280, 720
    scale_x = canvas_w / slide_w
    scale_y = canvas_h / slide_h

    rendered: list[Path] = []
    for idx, slide in enumerate(prs.slides, start=1):
        img = Image.new("RGB", (canvas_w, canvas_h), color=(248, 250, 252))
        draw = ImageDraw.Draw(img)

        # Subtle header bar showing slide number
        draw.rectangle([0, 0, canvas_w, 60], fill=(30, 41, 59))
        draw.text((28, 18), f"{pptx_path.name} — Slide {idx}", fill=(226, 232, 240), font=_load_font(22))

        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            text = shape.text_frame.text.strip()
            if not text:
                continue
            left = max(24, int(shape.left * scale_x))
            top = max(72, int(shape.top * scale_y))
            font_size = 26 if top < 180 else 20
            font = _load_font(font_size)
            for line_i, line in enumerate(text.splitlines()):
                y = top + line_i * (font_size + 8)
                if y < canvas_h - 24:
                    draw.text((left, y), line[:110], fill=(15, 23, 42), font=font)

        out_path = doc_out / f"{pptx_path.stem}_slide_{idx:02d}.png"
        img.save(out_path)
        rendered.append(out_path)

    logger.info("Rendered %d PPTX slide(s) from '%s' (Pillow fallback)", len(rendered), pptx_path.name)
    return rendered


def render_pptx_to_images(pptx_path: Path, output_dir: Path, dpi: int = 144) -> list[Path]:
    """Render PPTX slides to PNG images (LibreOffice if installed, else python-pptx + Pillow)."""
    doc_out = output_dir / pptx_path.stem
    doc_out.mkdir(parents=True, exist_ok=True)
    via_office = _render_pptx_with_libreoffice(pptx_path, doc_out, dpi=dpi)
    if via_office is not None:
        return via_office
    return _render_pptx_fallback_pillow(pptx_path, doc_out)


def render_document_to_images(doc_path: Path, output_dir: Path, dpi: int = 144) -> list[Path]:
    """Dispatch PDF or PPTX rendering to the appropriate converter."""
    ext = doc_path.suffix.lower()
    if ext == ".pdf":
        return render_pdf_to_images(doc_path, output_dir, dpi=dpi)
    if ext == ".pptx":
        return render_pptx_to_images(doc_path, output_dir, dpi=dpi)
    raise ValueError(f"Unsupported document extension: {ext}")
