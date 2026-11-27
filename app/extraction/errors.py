import errno
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager
from enum import Enum

"""Centralise la gestion des erreurs du service d’extraction.

Les erreurs sont présentées à l’utilisateur sous forme de messages clairs et
compréhensibles. Chaque membre de :class:`Failure` associe un code de sortie
OCR, un statut HTTP et un message explicatif.

:class:`ExtractionError` représente une erreur d’extraction et conserve sa
catégorie ainsi que, le cas échéant, des informations utiles au diagnostic.
La fonction :func:`failure_for` identifie notamment les erreurs de mémoire,
d’espace disque et d’interruption de processus. Si la cause ne peut pas être
identifiée, elle utilise la catégorie fournie par défaut.

Le gestionnaire :func:`error_context` intercepte les exceptions d’une
opération et les convertit en erreurs standardisées de type
:class:`ExtractionError`. Chaque page dispose de 30 minutes pour son extraction.
"""


PAGE_TIMEOUT = 30 * 60


class Failure(Enum):
    # Le processus OCR transmet la cause par son code de sortie, indépendamment des logs de Paddle.
    PDF_PASSWORD = (20, 422, "Ce PDF est protégé par un mot de passe. Envoyez une copie déverrouillée.")
    PDF_EMPTY = (21, 422, "Ce PDF ne contient aucune page. Envoyez un document avec au moins une page.")
    PDF_INVALID = (22, 422, "Impossible de lire la structure du PDF. Réexportez le document en PDF et renvoyez-le.")
    IMAGE_INVALID = (23, 422, "Impossible de décoder l’image. Elle peut être endommagée ou incomplète. Réexportez-la en PNG ou JPEG.")
    IMAGE_TOO_LARGE = (24, 413, "L’image dépasse la limite de pixels du décodeur. Réduisez sa résolution et renvoyez le document.")
    NO_RESULT = (25, 422, "Le moteur OCR n’a produit aucun résultat pour ce document. Vérifiez que le texte est visible et lisible.")
    MODEL_MISSING = (26, 503, "Un modèle OCR requis est absent. Vérifiez la présence des dossiers PP-DocLayoutV3 et PaddleOCR-VL-1.6 dans le répertoire des modèles du conteneur.")
    MODEL_INIT = (27, 503, "Le service n’a pas pu initialiser le moteur OCR. Vérifiez les modèles et le périphérique configuré dans le conteneur.")
    RAM = (28, 503, "Le service manque de mémoire vive pour cette extraction. Libérez de la RAM ou augmentez la mémoire allouée au conteneur.")
    VRAM = (29, 503, "La mémoire vidéo disponible est insuffisante pour cette extraction. Libérez de la VRAM puis réessayez.")
    DISK_FULL = (30, 507, "L’espace disque disponible pour les fichiers temporaires est insuffisant. Libérez de l’espace sur le stockage du conteneur.")
    TIMEOUT = (31, 504, "Le traitement a dépassé le délai autorisé. L’extraction du document a été annulée.")
    INTERRUPTED = (32, 503, "Un processus OCR s’est arrêté avant de terminer. Consultez les journaux du conteneur pour déterminer la cause de l’arrêt.")
    OUTPUT_MISSING = (33, 500, "Le moteur OCR n’a pas généré tous les fichiers de résultat. Le service ne peut pas fournir une archive complète.")
    OCR = (34, 500, "Le moteur OCR a échoué en traitant le document. Les journaux du conteneur contiennent le détail de l’erreur.")
    UPLOAD = (35, 500, "Le service n’a pas pu enregistrer le fichier reçu. Vérifiez que le dossier temporaire du conteneur est accessible en écriture.")
    ARCHIVE = (36, 500, "L’extraction est terminée, mais le service n’a pas pu préparer l’archive ZIP. Consultez les journaux du conteneur.")
    PDF_RENDER = (37, 500, "Le service n’a pas réussi à convertir les pages du PDF en images pour l’OCR. Les journaux du conteneur précisent l’erreur de conversion.")
    DEVICE = (38, 503, "La valeur de OCR_DEVICE est invalide. Configurez le conteneur avec cpu ou avec un périphérique GPU tel que gpu:0.")
    REGION = (39, 500, "Le moteur OCR n’a pas pu terminer l’extraction d’une région du document. Consultez les journaux du conteneur pour le diagnostic du moteur.")
    RECOVERY = (40, 500, "Le moteur OCR a échoué pendant la relecture des régions du document. Consultez les journaux du conteneur pour le diagnostic du moteur.")
    MARKDOWN = (41, 500, "Les régions ont été lues, mais le service n’a pas pu assembler leur texte dans le fichier document.md.")
    VRAM_RECOVERY = (
        42, 503,
        "La mémoire vidéo du GPU (VRAM) est insuffisante pour la relecture des régions du document. "
        "Libérez de la VRAM puis réessayez.",
    )

    def __init__(self, exit_code, status, detail):
        self.exit_code = exit_code
        self.status = status
        self.detail = detail


class ExtractionError(RuntimeError):
    def __init__(self, failure: Failure, diagnostic: str = ""):
        super().__init__(failure, diagnostic)
        self.failure = failure
        self.diagnostic = diagnostic

    def __str__(self):
        return self.diagnostic or self.failure.detail


class PageTimeout(ExtractionError):
    def __init__(self, page):
        self.page = page
        super().__init__(Failure.TIMEOUT, f"La page {page} a dépassé le délai de {PAGE_TIMEOUT // 60} minutes. "
                         "L’extraction du document entier a été annulée.")


def failure_for(exc: Exception, default: Failure) -> Failure:
    if isinstance(exc, ExtractionError):
        return exc.failure
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT):
        return Failure.DISK_FULL
    if isinstance(exc, BrokenProcessPool):
        return Failure.INTERRUPTED
    # Paddle peut signaler une allocation GPU impossible via un MemoryError Python.
    message = str(exc).lower()
    gpu_markers = (
        "out of memory error on gpu", "cuda out of memory", "cuda error: out of memory",
        "cudaerroroutofmemory", "cuda_error_out_of_memory",
    )
    if any(marker in message for marker in gpu_markers):
        if default is Failure.RECOVERY:
            return Failure.VRAM_RECOVERY
        return Failure.VRAM
    if isinstance(exc, MemoryError) or (isinstance(exc, OSError) and exc.errno == errno.ENOMEM):
        return Failure.RAM
    if "out of memory error on cpu" in message or "std::bad_alloc" in message:
        return Failure.RAM
    return default


@contextmanager
def error_context(default: Failure):
    try:
        yield
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(failure_for(exc, default)) from exc
