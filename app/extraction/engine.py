import os
from functools import lru_cache
from pathlib import Path

from app.extraction.errors import ExtractionError, Failure, error_context


def gpu_keep_loaded() -> bool:
    if not os.getenv("OCR_DEVICE", "cpu").startswith("gpu:"):
        return False
    value = os.getenv("OCR_GPU_KEEP_LOADED", "0")
    if value not in {"0", "1"}:
        raise ValueError(f"OCR_GPU_KEEP_LOADED doit valoir 0 ou 1 (valeur reçue : {value!r})")
    return value == "1"


def cpu_region_workers() -> int:
    if os.getenv("OCR_DEVICE", "cpu") != "cpu":
        return 1
    value = os.getenv("OCR_CPU_WORKERS", "1")
    if not value.isascii() or not value.isdecimal() or int(value) < 1:
        raise ValueError(f"OCR_CPU_WORKERS doit être un entier positif (valeur reçue : {value!r})")
    return int(value)


@lru_cache(maxsize=1)
def get_pipeline(cpu_threads=None):
    # Fonctionnement entièrement hors ligne
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"
    os.environ.setdefault("FLAGS_allocator_strategy", "naive_best_fit")

    # Configuration
    device = os.getenv("OCR_DEVICE", "cpu")
    configured_models_dir = os.getenv("OCR_MODELS_DIR")
    if configured_models_dir is None:
        models_dir = Path(__file__).resolve().parents[2] / "models"
    else:
        models_dir = Path(configured_models_dir)

    if device != "cpu" and not device.startswith("gpu:"):
        raise ExtractionError(Failure.DEVICE, f"Périphérique OCR invalide : {device}")

    layout_dir = models_dir / "PP-DocLayoutV3"
    vl_dir = models_dir / "PaddleOCR-VL-1.6"

    for path in (layout_dir, vl_dir):
        if not path.is_dir():
            raise ExtractionError(Failure.MODEL_MISSING, f"Modèle absent : {path}")

    with error_context(Failure.MODEL_INIT):
        from paddleocr import PaddleOCRVL

        return PaddleOCRVL(
            pipeline_version="v1.6",
            layout_detection_model_name="PP-DocLayoutV3",
            layout_detection_model_dir=str(layout_dir),
            vl_rec_model_name="PaddleOCR-VL-1.6-0.9B",
            vl_rec_model_dir=str(vl_dir),
            use_layout_detection=True,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_chart_recognition=False,
            use_seal_recognition=False,
            use_ocr_for_image_block=True,
            use_queues=False,
            device=device,
            markdown_ignore_labels=[],
            **({"cpu_threads": cpu_threads} if cpu_threads is not None else {}),
        )
