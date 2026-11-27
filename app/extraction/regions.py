"""
Cette fonction permet de découper une image en plusieurs régions pour un traitement par le moteur OCR.
Chaque région est ensuite traitée indépendamment, ce qui permet de gérer les images de grande taille.
"""


from contextlib import ExitStack, contextmanager
from math import ceil
from pathlib import Path

from PIL import Image

from app.extraction.errors import ExtractionError, Failure


@contextmanager
def open_rgb_page(source):
    with ExitStack() as images:
        try:
            original = images.enter_context(Image.open(source))
            if original.mode == "RGB":
                original.load()
                rgb = original
            else:
                rgb = images.enter_context(original.convert("RGB"))
                original.close()
        except Image.DecompressionBombError as exc:
            raise ExtractionError(Failure.IMAGE_TOO_LARGE) from exc
        except (OSError, SyntaxError, EOFError) as exc:
            if isinstance(exc, OSError) and exc.errno is not None:
                raise
            raise ExtractionError(Failure.IMAGE_INVALID) from exc
        yield rgb


def crop_region(page, region):
    crop = page.crop(region["bbox"])
    scale = region["scale"]
    size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
    if crop.size != size:
        crop = crop.resize(size, Image.Resampling.LANCZOS)
    return crop


def as_bgr(image):
    import numpy as np

    return np.ascontiguousarray(np.asarray(image)[:, :, ::-1])


def iter_image_regions(
    source: Path,
    band_height: int = 130,
    overlap: int = 5,
    scale: int = 3,
    max_width: int = 1536,
    max_height: int = 420
):
    with open_rgb_page(source) as image:
        width, height = image.size

        requested_scale = scale

        # Conserver toute la largeur si elle tient dans la limite GPU.
        if width <= max_width:
            scale = min(scale, max_width / width)
        else:
            scale = 1.0

        y_step = min(
            int(band_height * requested_scale / scale),
            int(max_height / scale) - 2 * overlap
        )
        if y_step <= 0:
            raise ValueError("Hauteur maximale insuffisante")

        if width * scale <= max_width:
            columns = 1
        else:
            x_capacity = max_width // scale - 2 * overlap
            if x_capacity <= 0:
                raise ValueError("Largeur maximale insuffisante")
            columns = ceil(width / x_capacity)

        x_step = ceil(width / columns)
        column_bounds = [
            (max(0, left - overlap), min(width, left + x_step + overlap))
            for left in range(0, width, x_step)
        ]
        for top in range(0, height, y_step):
            y0 = max(0, top - overlap)
            y1 = min(height, top + y_step + overlap)

            for x0, x1 in column_bounds:
                region = {"bbox": [x0, y0, x1, y1], "scale": scale}
                yield region, crop_region(image, region)


def split_image(source: Path, output_dir: Path, band_height: int = 130, overlap: int = 5,
                scale: int = 3, max_width: int = 1536, max_height: int = 420):
    output_dir.mkdir(parents=True, exist_ok=True)
    regions = []
    crops = iter_image_regions(source, band_height, overlap, scale, max_width, max_height)
    for number, (region, crop) in enumerate(crops, 1):
        path = output_dir / f"region_{number:03d}.png"
        crop.save(path, compress_level=1)
        region["path"] = str(path)
        regions.append(region)
    return regions
