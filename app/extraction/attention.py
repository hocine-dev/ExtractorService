from contextlib import contextmanager


"""Réduit la consommation de mémoire GPU (VRAM) pendant l'attention visuelle.

Le calcul de la matrice d'attention de PaddleOCR-VL est effectué par blocs
successifs de 64 Mio maximum, puis les résultats sont rassemblés.

Cette optimisation permet de traiter des images plus grandes sur des GPU
disposant de peu de VRAM, sans perte volontaire d'informations ni modification
des poids du modèle. Elle peut augmenter le temps de calcul, mais réduit le
risque d'erreur lié au manque de mémoire GPU.

La fonction originale de PaddleX est remplacée temporairement pendant
l'extraction, puis restaurée automatiquement, même en cas d'erreur.
"""


# Taille maximale d'une matrice de scores par bloc, hors autres tenseurs du modèle.
_SCORE_BLOCK_BYTES = 64 * 1024 * 1024


@contextmanager
def bounded_vision_attention():
    """Limite la mémoire temporaire du calcul d'attention visuelle de PaddleX 3.7.2."""
    import paddle
    from paddlex.inference.models.doc_vlm.modeling.paddleocr_vl import _siglip

    original = _siglip.eager_attention_forward

    def attention(module, query, key, value, attention_mask, **options):
        batch, heads, query_count, _ = query.shape
        # Le softmax de SigLIP utilise au minimum quatre octets par score (float32).
        row_bytes = batch * heads * key.shape[-2] * max(4, query.element_size())
        if query_count * row_bytes <= _SCORE_BLOCK_BYTES:
            return original(module, query, key, value, attention_mask, **options)

        rows = max(1, _SCORE_BLOCK_BYTES // row_bytes)
        outputs = []
        for start in range(0, query_count, rows):
            stop = min(start + rows, query_count)
            mask = attention_mask
            if mask is not None and mask.ndim >= 2 and mask.shape[-2] == query_count:
                mask = mask[..., start:stop, :]
            # Chaque requête garde toutes les clés pour son softmax. SiglipAttention
            # utilise la sortie [batch, requêtes, têtes, dimension] et ignore les scores.
            output = original(module, query[:, :, start:stop, :], key, value, mask, **options)[0]
            outputs.append(output)
        return paddle.concat(outputs, axis=1), None

    # Le worker GPU exécute une seule prédiction à la fois (use_queues=False).
    _siglip.eager_attention_forward = attention
    try:
        yield
    finally:
        _siglip.eager_attention_forward = original
