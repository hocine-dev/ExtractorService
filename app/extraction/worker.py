"""
Ce module organise l'ensemble du processus d'extraction : il prépare le document, découpe les pages en régions,
effectue leur reconnaissance OCR sur CPU ou GPU et déclenche une relecture des régions suspectes pour récupérer les textes
éventuellement oubliés. Il assemble ensuite les résultats dans un seul fichier Markdown,
en respectant l'ordre des régions et en conservant les tableaux, les textes et les références aux images extraites.
"""

import argparse
import json
import multiprocessing
import os
import shutil
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path

from app.extraction.engine import cpu_region_workers, get_pipeline
from app.extraction.errors import PAGE_TIMEOUT, ExtractionError, Failure, PageTimeout, error_context, failure_for
from app.extraction.formats import FILE_SIGNATURES, PDF_SUFFIX

# Propre à chaque processus CPU démarré avec spawn.
_cpu_init_failure = None


def _recovered_lines(region, position):
    from app.extraction.recovery import transcription

    for line in region.get("recovery", []):
        if line["position"] == position:
            text = transcription(line, region.get("table_cells") or [])
            if text:
                yield text


@error_context(Failure.MARKDOWN)
def _assemble_markdown(output: Path, regions) -> None:
    # Valider et assembler tous les fragments avant d'ouvrir le fichier final.
    with tempfile.SpooledTemporaryFile(
        max_size=1024 * 1024,
        mode="w+",
        encoding="utf-8",
        newline="\n",
        dir=output,
    ) as markdown:
        first_part = True
        for region in regions:
            name = region["name"]
            region_dir = output / "regions" / name
            md_files = sorted(region_dir.glob("*.md"))
            if not md_files:
                raise ExtractionError(Failure.OUTPUT_MISSING, f"Markdown absent pour {name}")

            prefix = f"regions/{name}/imgs/"
            for line in _recovered_lines(region, "before"):
                if not first_part:
                    markdown.write("\n\n")
                markdown.write(line)
                first_part = False
            for md_file in md_files:
                text = md_file.read_text(encoding="utf-8")
                text = text.replace('src="imgs/', f'src="{prefix}')
                text = text.replace("src='imgs/", f"src='{prefix}")
                text = text.replace("](imgs/", f"]({prefix}")

                if not first_part:
                    markdown.write("\n\n")
                markdown.write(text.strip("\n"))
                first_part = False
            for line in _recovered_lines(region, "after"):
                markdown.write("\n\n" + line)

        markdown.write("\n")
        markdown.seek(0)
        with (output / "document.md").open("w", encoding="utf-8") as final:
            shutil.copyfileobj(markdown, final)


@error_context(Failure.REGION)
def _extract_region(region, regions_output, cpu_threads=None, *, image=None):
    from app.extraction.recovery import table_cells_for_review

    if _cpu_init_failure is not None:
        raise ExtractionError(_cpu_init_failure)
    pipeline = get_pipeline(cpu_threads)
    name = region["name"]
    destination = regions_output / name
    destination.mkdir(parents=True, exist_ok=True)
    print(f"Extraction région {name}", flush=True)

    json_target = markdown_target = destination
    if image is None:
        ocr_input = region["path"]
    else:
        ocr_input = image
        # Paddle ne reçoit pas de nom de fichier avec un tableau NumPy.
        stem = name.removeprefix(f"page_{region['page']:04d}_")
        json_target = destination / f"{stem}_res.json"
        markdown_target = destination / f"{stem}.md"
    count = 0
    for result in pipeline.predict(
        input=ocr_input, max_new_tokens=2048, markdown_ignore_labels=[],
    ):
        result.save_to_json(save_path=str(json_target))
        result.save_to_markdown(save_path=str(markdown_target))
        region["table_cells"] = table_cells_for_review(result) if count == 0 else None
        count += 1

    region["results"] = count
    print(f"Région {name} terminée : {count}", flush=True)
    return region


@error_context(Failure.RECOVERY)
def _recover_regions(regions, pages, deadline, *, pool=None, workers=1, spotting=None):
    from app.extraction.recovery import recover_text

    pipeline = get_pipeline(None) if pool is None else None
    recover_text(pipeline, pages, regions, deadline, pool=pool, workers=workers, spotting=spotting)


def _load_cpu_model(load_lock):
    # La conversion des poids requiert de la mémoire temporaire dans chaque processus.
    global _cpu_init_failure
    with load_lock:
        try:
            get_pipeline(1)
        except Exception as exc:
            # Une exception qui sort de l’initialiseur serait masquée par BrokenProcessPool.
            traceback.print_exc()
            _cpu_init_failure = failure_for(exc, Failure.MODEL_INIT)


def _cpu_pool(workers):
    # Le worker Docker est un interpréteur dédié. Avant toute prédiction, un fork
    # partage les pages des poids en lecture et isole les écritures de chaque région.
    tasks = Path("/proc/self/task")
    if sys.platform == "linux" and tasks.is_dir() and len(list(tasks.iterdir())) == 1:
        get_pipeline(1)
        # Une bibliothèque native pourrait avoir démarré des threads au chargement.
        if len(list(tasks.iterdir())) == 1:
            return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("fork"))

    # En mode spawn, les enfants chargent leur modèle. Libérer celui éventuellement
    # utilisé par le parent pour une première page constituée d'une seule région.
    get_pipeline.cache_clear()
    context = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(
        max_workers=workers, mp_context=context,
        initializer=_load_cpu_model, initargs=(context.Lock(),),
    )


def _process_regions(regions, regions_output, pages, deadline, workers, pool):
    if pool is None:
        extracted = [_extract_region(region, regions_output) for region in regions]
        if extracted:
            _recover_regions(extracted, pages, deadline)
        return extracted

    extract = partial(_extract_region, regions_output=regions_output, cpu_threads=1)
    # Soumettre toutes les premières lectures en priorité. Un processus libéré
    # en fin de passe peut ensuite relire un tableau déjà extrait.
    primary = {pool.submit(extract, region): i for i, region in enumerate(regions)}
    from app.extraction.recovery import submit_spotting

    extracted = [None] * len(regions)
    spotting = {}
    try:
        for future in as_completed(primary):
            region = future.result()
            extracted[primary.pop(future)] = region
            if (region.get("table_cells") is not None and len(spotting) < workers
                    and time.monotonic() < deadline):
                spotting[region["name"]] = submit_spotting(pool, region, deadline)

        if any(region.get("table_cells") is not None for region in extracted):
            _recover_regions(extracted, pages, deadline, pool=pool, workers=workers,
                             spotting=spotting)
        return extracted
    finally:
        for future in spotting.values():
            future.cancel()


def extract_to_directory(source: Path, output: Path, in_memory_regions: bool, *, progress=None) -> None:
    def start_page(number):
        nonlocal deadline
        deadline = time.monotonic() + PAGE_TIMEOUT
        if progress is not None:
            progress((number, deadline))

    deadline = 0
    start_page(1)
    workers = cpu_region_workers()
    if workers > 1:
        for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[variable] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from app.extraction.regions import as_bgr, iter_image_regions, split_image

    if not source.is_file():
        raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=True)
    regions_output = output / "regions"
    in_memory = in_memory_regions and os.getenv("OCR_DEVICE", "cpu").startswith("gpu:")
    regions = []
    pages = []

    with ExitStack() as resources:
        extension = source.suffix.lower()
        if extension == PDF_SUFFIX:
            from app.extraction.pdf import iter_pdf_pages

            paths = iter_pdf_pages(source, output / "page_inputs", start_page)
            resources.enter_context(closing(paths))
        elif extension in FILE_SIGNATURES:
            paths = [source]
        else:
            raise ValueError("Format non supporté")

        pool_resources = resources.enter_context(ExitStack())
        pool = None
        pool_size = 0
        for page_number, page_path in enumerate(paths, 1):
            pages.append(page_path)
            page_name = f"page_{page_number:04d}"
            if in_memory:
                crops = iter_image_regions(page_path)
            else:
                inputs = split_image(page_path, output / "region_inputs" / page_name)
                crops = ((region, None) for region in inputs)

            page_regions = []
            for number, (region, crop) in enumerate(crops, 1):
                region["page"] = page_number
                region["recovery"] = []
                region["name"] = f"{page_name}_region_{number:03d}"
                if crop is not None:
                    _extract_region(region, regions_output, image=as_bgr(crop))
                page_regions.append(region)

            if in_memory:
                _recover_regions(page_regions, pages, deadline)
            else:
                needed = min(workers, len(page_regions))
                if needed > 1 and needed > pool_size:
                    pool_resources.close()
                    pool = pool_resources.enter_context(_cpu_pool(needed))
                    pool_size = needed
                page_regions = _process_regions(page_regions, regions_output, pages, deadline, needed, pool)
            if time.monotonic() >= deadline:
                raise PageTimeout(page_number)
            if not page_regions or any(not region["results"] for region in page_regions):
                raise ExtractionError(Failure.NO_RESULT)
            regions.extend(page_regions)

        # La dernière page est complète. La fermeture du pool et l’assemblage suivent.
        if progress is not None:
            progress((0, time.monotonic() + PAGE_TIMEOUT))

    total = sum(region["results"] for region in regions)
    manifest = []
    for region in regions:
        entry = {
            "region": region["name"],
            "page": region["page"],
            "bbox": region["bbox"],
            "scale": region["scale"],
            "input_file": None if in_memory else str(Path(region["path"]).relative_to(output)),
            "output_dir": str((regions_output / region["name"]).relative_to(output)),
            "results": region["results"],
        }
        if region["recovery"]:
            entry["recovery"] = region["recovery"]
        manifest.append(entry)

    (output / "regions_manifest.json").write_text(
        json.dumps({
            "source": source.name,
            "regions": manifest
        }, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    _assemble_markdown(output, regions)

    print(f"Extraction terminée : {total} régions traitées")


def serve_documents(connection):
    # Un seul fil exécute les prédictions pendant toute la vie de ce processus.
    if os.name == "posix":
        os.setsid()  # Le superviseur peut arrêter aussi les processus des régions CPU.
    with connection:
        while True:
            try:
                source, output, in_memory = connection.recv()
            except EOFError:
                return
            try:
                extract_to_directory(source, output, in_memory, progress=connection.send)
            except Exception as exc:
                traceback.print_exc()
                connection.send(failure_for(exc, Failure.OCR))
                return
            connection.send(None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--in-memory-regions", action="store_true")
    args = parser.parse_args()
    from app.extraction.runner import close_gpu_worker, extract_document

    try:
        extract_document(Path(args.input), Path(args.output), in_memory_regions=args.in_memory_regions)
    finally:
        close_gpu_worker()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        sys.exit(failure_for(exc, Failure.OCR).exit_code)
