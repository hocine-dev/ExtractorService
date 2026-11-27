import logging
import shutil
import tempfile
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import BinaryIO

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from app.extraction.engine import cpu_region_workers, gpu_keep_loaded
from app.extraction.errors import ExtractionError, Failure, PageTimeout, error_context, failure_for
from app.extraction.formats import FILE_SIGNATURES
from app.extraction.runner import close_gpu_worker, extract_document as run_ocr

MAX_UPLOAD_SIZE = 50 * 1024 * 1024
UPLOAD_CHUNK_SIZE = 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    cpu_region_workers()
    gpu_keep_loaded()
    try:
        yield
    finally:
        await run_in_threadpool(close_gpu_worker)


app = FastAPI(
    title="ExtractorService",
    description="Microservice d'extraction documentaire",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def healthcheck():
    return {
        "status": "ok",
        "service": "extractorservice",
        "version": "0.1.0"
    }


def _write_upload(source: Path, upload: BinaryIO, header: bytes) -> None:
    size = len(header)
    with source.open("wb") as destination:
        destination.write(header)

        while chunk := upload.read(UPLOAD_CHUNK_SIZE):
            size += len(chunk)
            if size > MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"Le fichier dépasse la limite de {MAX_UPLOAD_SIZE // (1024 * 1024)} Mo par envoi. "
                        "Réduisez sa taille ou envoyez-le en plusieurs parties."
                    ),
                )
            destination.write(chunk)


def _process_upload(
    source: Path,
    output_dir: Path,
    archive_path: Path,
    upload: BinaryIO,
    header: bytes,
) -> None:
    _write_upload(source, upload, header)
    with error_context(Failure.OCR):
        run_ocr(source, output_dir, in_memory_regions=True)

    markdown_path = output_dir / "document.md"
    if not markdown_path.is_file():
        raise ExtractionError(Failure.OUTPUT_MISSING)

    with error_context(Failure.ARCHIVE), zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(markdown_path, arcname="document.md")

        for image in sorted((output_dir / "regions").glob("*/imgs/**/*")):
            if image.is_file():
                already_compressed = image.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
                archive.write(
                    image, arcname=image.relative_to(output_dir),
                    compress_type=zipfile.ZIP_STORED if already_compressed else zipfile.ZIP_DEFLATED,
                )


@app.post("/extract")
async def extract_document(file: UploadFile = File(...)):
    work_dir = None
    try:
        extension = Path(file.filename or "").suffix.lower()
        signature = FILE_SIGNATURES.get(extension)
        if signature is None:
            raise HTTPException(
                status_code=400,
                detail=f"Extension non prise en charge. Les extensions acceptées sont {', '.join(FILE_SIGNATURES)}.",
            )
        header = await file.read(8)
        if not header:
            raise HTTPException(status_code=400, detail="Le fichier envoyé est vide. Sélectionnez un document contenant des données.")
        if not header.startswith(signature):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Le contenu du fichier ne correspond pas à son extension {extension}. "
                    "Vérifiez le format d’origine ou réexportez le document."
                ),
            )

        work_dir = Path(tempfile.mkdtemp(prefix="extractorservice_"))
        source = work_dir / f"document{extension}"
        output_dir = work_dir / "output"
        archive_path = work_dir / "extraction.zip"
        await run_in_threadpool(
            _process_upload, source, output_dir, archive_path, file.file, header
        )

        return FileResponse(
            path=archive_path,
            filename="extraction.zip",
            media_type="application/zip",
            background=BackgroundTask(
                shutil.rmtree,
                work_dir,
                ignore_errors=True
            )
        )
    except Exception as exc:
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        if isinstance(exc, HTTPException):
            raise
        logging.exception("Échec de l'extraction")
        failure = failure_for(exc, Failure.UPLOAD)
        detail = str(exc) if isinstance(exc, PageTimeout) else failure.detail
        raise HTTPException(status_code=failure.status, detail=detail) from exc

    finally:
        await file.close()


@app.exception_handler(RequestValidationError)
async def explain_upload_validation(request: Request, exc: RequestValidationError):
    if request.scope.get("endpoint") is extract_document:
        errors = []
        for error in exc.errors():
            if tuple(error["loc"]) == ("body", "file"):
                error = {**error, "msg": "Joignez un fichier PDF, JPEG ou PNG dans le champ « file » du formulaire multipart."}
            errors.append(error)
        exc = RequestValidationError(errors, body=exc.body)
    return await request_validation_exception_handler(request, exc)
