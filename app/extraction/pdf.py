"""
Cette fonction transforme chaque page d'un PDF en image PNG pour permettre son traitement par le moteur OCR.
Si la page contient uniquement une image couvrant toute sa surface et respecte les conditions de validation,
elle récupère directement cette image pour préserver sa qualité originale ;
sinon, elle convertit la page en image à 120 DPI par défaut."""


import io
from pathlib import Path

import pymupdf

from app.extraction.errors import ExtractionError, Failure, error_context
from app.extraction.regions import open_rgb_page


@error_context(Failure.PDF_RENDER)
def _render_page(pdf, index, image_path, dpi):
    page = pdf[index - 1]
    # Détecter une page constituée d'une seule image
    infos = page.get_image_info(xrefs=True)
    use_original = False

    if (
        len(infos) == 1
        and infos[0].get("xref", 0) > 0
        and page.rotation == 0
        and not page.get_text("words")
        and not page.get_drawings()
        and page.first_annot is None
    ):
        info = infos[0]
        bbox = pymupdf.Rect(info["bbox"])
        page_rect = page.rect
        transform = info["transform"]

        # L'image doit couvrir exactement la page
        full_page = all(
            abs(a - b) < 0.5
            for a, b in zip(bbox, page_rect)
        )

        # Pas de rotation ou de retournement de l'image
        simple_transform = (
            abs(transform[1]) < 1e-6
            and abs(transform[2]) < 1e-6
            and transform[0] > 0
            and transform[3] > 0
        )

        if full_page and simple_transform:
            raw = pdf.extract_image(info["xref"])["image"]

            with open_rgb_page(io.BytesIO(raw)) as original:
                original.save(image_path, compress_level=1)

            use_original = True
            print(f"Page {index} : image originale récupérée")

    # Méthode classique pour les pages plus complexes
    if not use_original:
        pixmap = page.get_pixmap(
            dpi=dpi,
            alpha=False
        )
        pixmap.save(image_path)
        print(f"Page {index} : rendu PDF à {dpi} DPI")


def iter_pdf_pages(source, output_dir, start_page, dpi=120):
    with error_context(Failure.PDF_RENDER):
        output_dir.mkdir(parents=True, exist_ok=True)
        try:
            document = pymupdf.open(str(source))
        except pymupdf.FileDataError as exc:
            raise ExtractionError(Failure.PDF_INVALID) from exc

    with document as pdf:
        if pdf.needs_pass:
            raise ExtractionError(Failure.PDF_PASSWORD)
        if pdf.page_count == 0:
            raise ExtractionError(Failure.PDF_EMPTY)
        for index in range(1, pdf.page_count + 1):
            if index > 1:
                start_page(index)
            image_path = output_dir / f"page_{index:04d}.png"
            _render_page(pdf, index, image_path, dpi)
            yield image_path


def render_pdf_pages(source: Path, output_dir: Path, dpi: int = 120) -> list[Path]:
    return list(iter_pdf_pages(source, output_dir, lambda index: None, dpi))
