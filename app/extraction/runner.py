"""
Cette fonction exécute l'extraction d'un document en utilisant le moteur OCR.
Elle gère le verrouillage pour éviter les conflits lors de l'extraction de plusieurs documents simultanément.
"""


import multiprocessing
import os
import signal
import time
from multiprocessing.connection import wait
from pathlib import Path
from threading import Lock

from app.extraction.engine import gpu_keep_loaded
from app.extraction.errors import PAGE_TIMEOUT, ExtractionError, Failure, PageTimeout
from app.extraction.formats import FILE_SIGNATURES

# Un seul document à la fois partage le budget CPU ou GPU du conteneur.
extraction_lock = Lock()


class _OCRWorker:
    def __init__(self):
        from app.extraction.worker import serve_documents

        ctx = multiprocessing.get_context("spawn")
        self.connection, child = ctx.Pipe()
        self.process = ctx.Process(target=serve_documents, args=(child,))
        try:
            self.process.start()
        except BaseException:
            self.connection.close()
            raise
        finally:
            child.close()

    def extract(self, source, output_dir, in_memory_regions):
        try:
            self.connection.send((source, output_dir, in_memory_regions))
            page = 1
            deadline = time.monotonic() + PAGE_TIMEOUT
            while True:
                remaining = deadline - time.monotonic()
                ready = wait((self.connection, self.process.sentinel), timeout=max(0, remaining))
                if not ready:
                    if page:
                        raise PageTimeout(page)
                    raise ExtractionError(Failure.TIMEOUT)
                if self.connection not in ready:
                    raise ExtractionError(Failure.INTERRUPTED)
                message = self.connection.recv()
                if message is None:
                    return
                if isinstance(message, Failure):
                    if message is Failure.TIMEOUT and page:
                        raise PageTimeout(page)
                    raise ExtractionError(message)
                # Le worker ne renouvelle le délai qu'en changeant de page ou de phase.
                page, deadline = message
        except (EOFError, OSError) as exc:
            raise ExtractionError(Failure.INTERRUPTED) from exc

    def close(self, *, abort=False):
        self.connection.close()
        if not abort:
            self.process.join(timeout=1)
        if abort or self.process.is_alive():
            if os.name == "posix":
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    # Le worker peut être mort ou ne pas avoir encore créé sa session.
                    if self.process.is_alive():
                        self.process.kill()
            elif self.process.is_alive():
                self.process.kill()
            self.process.join()
        self.process.close()


_gpu_worker = None


def close_gpu_worker():
    global _gpu_worker
    with extraction_lock:
        if _gpu_worker is not None:
            _gpu_worker.close()
            _gpu_worker = None


def extract_document(source: Path, output_dir: Path, *, in_memory_regions: bool = False) -> None:
    """
    Extrait le contenu brut d'un document avec PaddleOCR-VL.

    Conserve les résultats Markdown, JSON et les images
    générés par le moteur, sans correction ni traitement métier.
    """

    global _gpu_worker
    source = Path(source).resolve()
    output_dir = Path(output_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Document introuvable : {source}")
    if source.suffix.lower() not in FILE_SIGNATURES:
        raise ValueError("Format non supporté")
    output_dir.mkdir(parents=True, exist_ok=True)

    with extraction_lock:
        keep_loaded = gpu_keep_loaded()
        if _gpu_worker is not None and not _gpu_worker.process.is_alive():
            _gpu_worker.close()
            _gpu_worker = None
        worker = _gpu_worker if keep_loaded and _gpu_worker is not None else _OCRWorker()
        try:
            worker.extract(source, output_dir, in_memory_regions)
        except BaseException:
            if worker is _gpu_worker:
                _gpu_worker = None
            worker.close(abort=True)
            raise
        if keep_loaded:
            _gpu_worker = worker
        else:
            worker.close()
        if not any(output_dir.rglob("*_res.json")):
            raise ExtractionError(Failure.OUTPUT_MISSING)
