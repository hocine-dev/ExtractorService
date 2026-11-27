"""Relecture des bandes dont le contenu a été interprété comme un grand tableau."""

import logging
import math
import os
import re
import time
import unicodedata
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack, nullcontext
from difflib import SequenceMatcher
from functools import cache, partial
from hashlib import sha256
from itertools import groupby

import numpy as np
from bs4 import BeautifulSoup
from PIL import Image

from app.extraction.attention import bounded_vision_attention
from app.extraction.regions import as_bgr, crop_region, open_rgb_page


"""Pour comparer deux lectures OCR, on uniformise les caractères et on ignore
les différences de majuscules et d’espacement. Par exemple, « Total HT »
et « TOTALHT » donnent tous les deux « totalht ».
"""
def _key(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


"""On vérifie si une cellule contient déjà le texte recherché. Les nombres
doivent correspondre en entier pour éviter de confondre « 123 » et « 1234 ».
"""
def _contained(key, cells):
    digits = set(re.findall(r"\d+", key))
    if not digits:
        return any(key in cell for cell in cells)
    return any(key in cell and digits.issubset(re.findall(r"\d+", cell)) for cell in cells)


"""On choisit le texte à ajouter au Markdown. Si les lectures concordent,
on garde la ligne confirmée. En cas de variante, on ajoute le texte relu
sur le recadrage seulement s’il manque dans les cellules du tableau.
"""
def transcription(line, table_cells):
    if "alternative" not in line:
        return line["text"]
    if line.get("alternative_source") == "crop":
        cropped = line["alternative"]
        if not _contained(_key(cropped), (_key(cell) for cell in table_cells)):
            return cropped
    return None


"""On récupère le texte des cellules pour la relecture si la bande contient
un seul bloc, identifié comme un tableau. Il doit couvrir au moins 75 % de
la bande et arriver à 2 % ou moins de l’un de ses bords.
"""
def table_cells_for_review(result):
    blocks = result["parsing_res_list"]
    if len(blocks) != 1 or blocks[0].label != "table":
        return None
    x0, y0, x1, y1 = blocks[0].bbox
    w, h = result["width"], result["height"]
    coverage = (x1 - x0) * (y1 - y0) / (w * h)
    margin = min(x0 / w, y0 / h, (w - x1) / w, (h - y1) / h)
    if coverage < 0.75 or margin > 0.02:
        return None
    table = BeautifulSoup(blocks[0].content, "html.parser")
    return [cell.get_text(" ", strip=True) for cell in table.find_all(["td", "th"])]


"""On calcule la surface commune à deux rectangles. Par exemple, si leur
partie commune mesure 10 pixels sur 5, le résultat vaut 50 pixels carrés.
"""
def _intersection(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return width * height


"""On demande au modèle de repérer les lignes de texte visibles dans une région.
Pour chaque ligne, on renvoie le texte lu et les coordonnées de son rectangle
sur la page entière afin de pouvoir la retrouver et la relire.
"""
def _spot_lines(pipeline, region, *, image=None):
    x0, y0, x1, y1 = region["bbox"]
    gpu = os.getenv("OCR_DEVICE", "cpu").startswith("gpu:")
    with bounded_vision_attention() if gpu else nullcontext():
        results = pipeline.predict(
            input=region["path"] if image is None else image,
            use_layout_detection=False, prompt_label="spotting",
            max_new_tokens=2048,
        )
    for result in results:
        sx = (x1 - x0) / result["width"]
        sy = (y1 - y0) / result["height"]
        spots = result.get("spotting_res") or {}
        for text, poly in zip(spots.get("rec_texts", []), spots.get("rec_polys", [])):
            if not text.strip() or len(poly) < 3:
                continue
            xs, ys = zip(*poly)
            if not all(math.isfinite(v) for v in (*xs, *ys)):
                continue
            box = (max(x0, math.floor(x0 + min(xs) * sx)), max(y0, math.floor(y0 + min(ys) * sy)),
                   min(x1, math.ceil(x0 + max(xs) * sx)), min(y1, math.ceil(y0 + max(ys) * sy)))
            if box[2] > box[0] and box[3] > box[1]:
                yield text.strip(), box


"""On découpe l’image autour d’une ligne en gardant une petite marge pour
éviter de couper les lettres. On ajuste ensuite sa taille et on prépare
les couleurs dans l’ordre attendu par Paddle pour la relecture.
"""
def _crop_line(page, box, scale):
    pad = max(1, round((box[3] - box[1]) * 0.15))
    crop = page.crop((max(0, box[0] - pad), max(0, box[1] - pad),
                      min(page.width, box[2] + pad), min(page.height, box[3] + pad))).convert("RGB")
    if scale != 1:
        crop = crop.resize((max(1, round(crop.width * scale)), max(1, round(crop.height * scale))),
                           Image.Resampling.LANCZOS)
    return np.ascontiguousarray(np.asarray(crop)[:, :, ::-1])  # Paddle attend du BGR.


"""On demande au modèle de relire l’image découpée autour d’une ligne.
On rassemble les mots lus pour pouvoir les comparer à la première lecture.
"""
def _confirm(pipeline, image):
    return " ".join(
        block.content.strip()
        for result in pipeline.predict(input=image, use_layout_detection=False, prompt_label="ocr",
                                       max_new_tokens=256)
        for block in result["parsing_res_list"] if block.content.strip()
    )


"""On utilise les dimensions et une empreinte des pixels pour reconnaître
deux images identiques et réutiliser le résultat de leur lecture.
"""
def _crop_key(image):
    return image.shape, sha256(image).digest()


"""Pour chaque nombre d’au moins trois chiffres absent du tableau, on cherche
une valeur proche parmi les nombres connus, par exemple « 01234 » pour « 001234 ».
On renvoie la valeur trouvée seulement si une seule possibilité ressort du texte.
"""
def _close_number(text, numbers):
    alternatives = set()
    for value in re.findall(r"\d{3,}", text):
        if value in numbers:
            continue
        for old in numbers:
            if old != value and abs(len(old) - len(value)) <= 1:
                ratio = SequenceMatcher(None, value, old, autojunk=False).ratio()
                if ratio >= 1 - 1 / max(len(old), len(value)):
                    alternatives.add(old)
    return alternatives.pop() if len(alternatives) == 1 else None


def _compare_lines(region, lines):
    """Repérer les lectures déjà présentes et l'emplacement des ajouts possibles."""
    cells = {_key(cell) for cell in region["table_cells"] if cell}
    keyed_lines = [(text, box, _key(text)) for text, box in lines]
    anchors = [box for _, box, key in keyed_lines if key in cells]
    spotted = {key for _, _, key in keyed_lines}
    first_row = min((box[1] for box in anchors), default=-1)
    for text, box, key in sorted(keyed_lines, key=lambda item: (item[1][1], item[1][0])):
        if not any(c.isalnum() for c in key):
            continue

        # Une ligne au-dessus de toutes les cellules identifiées peut être le titre,
        # même si les mêmes mots apparaissent dans le libellé d'une cellule.
        above = box[3] <= first_row
        # Ne pas confondre deux identifiants dont l'un contient un zéro de plus.
        repeated_as_heading = above and any(key != other and key in other for other in spotted)
        present = key in cells or (not repeated_as_heading and _contained(key, cells))
        yield text, box, above, present


def _record_confirmation(region, line, overlapping_cells, numbers, seen, checked):
    text, box, above = line
    key = _key(text)
    if not checked:
        return
    note = {"text": text, "bbox": list(box), "position": "before" if above else "after"}
    checked_key = _key(checked)
    if checked_key != key:
        # Signaler une variante numérique uniquement si les deux lectures
        # désignent le même champ et diffèrent effectivement sur les chiffres.
        digits = re.findall(r"\d+", key)
        checked_digits = re.findall(r"\d+", checked_key)
        if (not digits or not checked_digits or digits == checked_digits or
                re.sub(r"\d+", "#", key) != re.sub(r"\d+", "#", checked_key) or
                SequenceMatcher(None, key, checked_key, autojunk=False).ratio() < 0.7):
            return
        note["alternative"] = checked
        note["alternative_source"] = "crop"
    elif re.search(r"\d{3,}", text):
        shape = re.sub(r"\d+", "#", key)
        related = [cell for cell in overlapping_cells if shape in re.sub(r"\d+", "#", _key(cell))]
        old = _close_number(text, numbers.union(re.findall(r"\d{3,}", " ".join(related))))
        if old:
            note["alternative"] = old
            note["alternative_source"] = "table"
    region["recovery"].append(note)
    seen[key].append(box)


def _read_before_deadline(read, pipeline, deadline, data):
    if time.monotonic() >= deadline:
        return None
    if pipeline is None:
        # Dans le pool CPU, chaque processus réutilise son pipeline de la première passe.
        from app.extraction.engine import get_pipeline

        pipeline = get_pipeline(1)
    return read(pipeline, data)


def _spot_region(pipeline, region):
    return list(_spot_lines(pipeline, region))


def submit_spotting(pool, region, deadline):
    # Le modèle a seulement besoin du fichier et des coordonnées du repère.
    data = {"bbox": region["bbox"], "path": region["path"]}
    return pool.submit(_read_before_deadline, _spot_region, None, deadline, data)


def _confirm_page(tables, pending, seen, read_crop, workers, deadline, *, parallel):
    in_flight = deque()
    active = set()

    def finish_next():
        _, _, record, future = in_flight.popleft()
        record(future.result())
        active.discard(future)

    try:
        for region, lines in pending:
            neighbors = [other for other in tables if other is not region and
                         _intersection(region["bbox"], other["bbox"])]
            numbers = set(re.findall(r"\d{3,}", " ".join(region["table_cells"])))
            for line in lines:
                text, box, _ = line
                key = _key(text)
                area = (box[2] - box[0]) * (box[3] - box[1])
                if len(active) == workers:
                    # Toute lecture terminée libère une place pour le prochain recadrage.
                    _, active = wait(active, return_when=FIRST_COMPLETED)
                while in_flight and in_flight[0][-1].done():
                    finish_next()
                # Attendre une lecture antérieure uniquement si elle peut éliminer
                # cette occurrence selon la règle de chevauchement de « seen ».
                dependency = next((job for job in reversed(in_flight)
                                   if job[0] == key and _intersection(box, job[1]) >= 0.6 * area), None)
                if dependency is not None:
                    while in_flight[0] is not dependency:
                        finish_next()
                    finish_next()
                if time.monotonic() >= deadline:
                    break
                if any(_intersection(box, old) >= 0.6 * area for old in seen[key]):
                    continue
                overlapping_cells = [
                    cell for other in neighbors if _intersection(box, other["bbox"]) >= 0.6 * area
                    for cell in other["table_cells"]
                ]
                if len(key) >= 4 and _contained(key, (_key(cell) for cell in overlapping_cells)):
                    continue
                record = partial(_record_confirmation, region, line, overlapping_cells, numbers, seen)
                try:
                    if parallel:
                        future = read_crop(tuple(box), region["scale"])
                        active.add(future)
                        in_flight.append((key, box, record, future))
                    else:
                        record(read_crop(box, region["scale"]))
                except (RuntimeError, ValueError, OSError):
                    # Une erreur sur ce recadrage conserve les confirmations précédentes.
                    while in_flight:
                        finish_next()
                    raise
        while in_flight:
            finish_next()
    finally:
        for _, _, _, future in in_flight:
            future.cancel()


def _missing_lines(region, lines, seen):
    missing = []
    for text, box, above, present in _compare_lines(region, lines):
        if present:
            seen[_key(text)].append(box)
        else:
            missing.append((text, box, above))
    return missing


def _independent_crops(region, missing, tables, seen):
    """Recadrages dont aucun autre repérage de cette page ne peut changer la sélection."""
    neighbors = [other["bbox"] for other in tables if other is not region
                 and _intersection(region["bbox"], other["bbox"])]
    previous = defaultdict(list)
    for text, box, _ in missing:
        key = _key(text)
        area = (box[2] - box[0]) * (box[3] - box[1])
        threshold = 0.6 * area
        duplicate = any(_intersection(box, old) >= threshold for old in previous[key])
        previous[key].append(box)
        if (not duplicate and not any(_intersection(box, other) >= threshold for other in neighbors)
                and not any(_intersection(box, old) >= threshold for old in seen.get(key, ()))):
            yield tuple(box), region["scale"]


def _parallel_readings(tables, spotting, seen, submit_crop, pool, workers, deadline):
    spots = {}
    early = set()
    ready = deque()
    readings = [None] * len(tables)
    try:
        for index, region in enumerate(tables):
            future = spotting.pop(region.get("name"), None)
            if future is None:
                future = submit_spotting(pool, region, deadline)
            spots[future] = index

        while spots:
            done, _ = wait(spots.keys() | early, return_when=FIRST_COMPLETED)
            early.difference_update(done)
            for future in done:
                if future not in spots:
                    continue
                index = spots.pop(future)
                lines = future.result()
                if lines is None:
                    return None
                region = tables[index]
                local_seen = defaultdict(list)
                missing = _missing_lines(region, lines, local_seen)
                readings[index] = (local_seen, missing)
                if spots:
                    ready.extend(_independent_crops(region, missing, tables, local_seen))

            # Pendant un long repérage, attribuer les places libres aux lignes
            # certaines. Les décisions et l'assemblage restent en ordre de lecture.
            while spots and ready and len(spots) + len(early) < workers and time.monotonic() < deadline:
                box, scale = ready.popleft()
                try:
                    future = submit_crop(box, scale)
                except BrokenProcessPool:
                    raise
                except (RuntimeError, ValueError, OSError):
                    # La passe ordonnée traitera l'erreur à la position de la ligne.
                    continue
                if not future.done():
                    early.add(future)

        # Fusionner les lignes présentes dans le même ordre que la passe séquentielle.
        pending = []
        for region, (local_seen, missing) in zip(tables, readings):
            for key, boxes in local_seen.items():
                seen[key].extend(boxes)
            if missing:
                pending.append((region, missing))
        return pending
    finally:
        for future in spots:
            future.cancel()


def _recover_parallel_page(pages, page_number, tables, seen, pool, workers, deadline, spotting):
    with ExitStack() as resources:
        @cache
        def open_page():
            return resources.enter_context(Image.open(pages[page_number - 1]))

        by_pixels = {}

        @cache
        def submit_crop(box, scale):
            image = _crop_line(open_page(), box, scale)
            # Deux positions différentes peuvent contenir exactement la même image BGR.
            key = _crop_key(image)
            if key not in by_pixels:
                future = pool.submit(_read_before_deadline, _confirm, None, deadline, image)
                by_pixels[key] = future
                resources.callback(future.cancel)
            return by_pixels[key]

        pending = _parallel_readings(tables, spotting, seen, submit_crop, pool, workers, deadline)
        if pending:
            _confirm_page(tables, pending, seen, submit_crop, workers, deadline, parallel=True)


def _confirm_serial_page(path, tables, pending, seen, pipeline, deadline):
    texts_by_pixels = {} if os.getenv("OCR_DEVICE", "cpu").startswith("gpu:") else None
    with Image.open(path) as page:
        def read_crop(box, scale):
            image = _crop_line(page, box, scale)
            if texts_by_pixels is None:
                return _confirm(pipeline, image)
            key = _crop_key(image)
            if key not in texts_by_pixels:
                texts_by_pixels[key] = _confirm(pipeline, image)
            return texts_by_pixels[key]

        _confirm_page(tables, pending, seen, read_crop, 1, deadline, parallel=False)


def recover_text(pipeline, pages, regions, deadline, *, pool=None, workers=1, spotting=None):
    if spotting is None:
        spotting = {}
    for page_number, group in groupby(regions, key=lambda item: item["page"]):
        tables = [region for region in group if region.get("table_cells") is not None]
        seen = defaultdict(list)
        pending = []
        try:
            if time.monotonic() >= deadline:
                return
            if pool is None:
                # Sur le chemin API GPU, reconstruire les seules bandes à relire
                # depuis la page source, avec le découpage de la première passe.
                source = (open_rgb_page(pages[page_number - 1])
                          if tables and "path" not in tables[0] else nullcontext())
                with source as page:
                    for region in tables:
                        if time.monotonic() >= deadline:
                            return
                        if page is None:
                            lines = _spot_region(pipeline, region)
                        else:
                            image = as_bgr(crop_region(page, region))
                            lines = list(_spot_lines(pipeline, region, image=image))
                        missing = _missing_lines(region, lines, seen)
                        if missing:
                            pending.append((region, missing))
                if pending:
                    _confirm_serial_page(pages[page_number - 1], tables, pending, seen, pipeline, deadline)
            elif tables:
                _recover_parallel_page(pages, page_number, tables, seen, pool, workers, deadline, spotting)
        except BrokenProcessPool:
            raise
        except (RuntimeError, ValueError, OSError) as error:
            logging.error("Échec de la relecture de la page %s : %s", page_number, error)
            raise
