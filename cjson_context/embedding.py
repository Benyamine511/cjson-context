"""Similarity engine: optional sentence-transformers model, lexical fallback.

* Thread-safe per-model singleton (double-checked locking, idempotent
  ``__init__``).
* Bounded LRU embedding cache (default 4,096 entries).
* *Any* model initialisation error (missing package, no network, corrupt
  weights, CUDA error...) falls back to the deterministic lexical backend;
  the error type is exposed as ``backend_error``, never the message.
* ``numpy`` is imported lazily, only when a model is actually loaded.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, ClassVar

from .similarity import LexicalSimilarity, content_tokens, field_grounding

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CACHE_SIZE = 4096
#: cosine similarity above which a field name counts as grounded (semantic mode)
FIELD_SIMILARITY_THRESHOLD = 0.3
SEMANTIC_STEP_MATCH_THRESHOLD = 0.3
_NOVECTOR = "Vector embeddings require sentence-transformers; current backend is lexical"


class EmbeddingEngine:
    _instances: ClassVar[dict[str, EmbeddingEngine]] = {}
    _class_lock: ClassVar[threading.Lock] = threading.Lock()

    _model_name: str
    _model: Any
    _backend: str | None
    _backend_error: str | None
    _cache: OrderedDict[str, Any]
    _cache_size: int
    _lock: threading.RLock
    _lexical: LexicalSimilarity

    def __new__(  # noqa: PYI034 - typing.Self needs Python 3.11
        cls, model_name: str = DEFAULT_MODEL, cache_size: int = DEFAULT_CACHE_SIZE
    ) -> EmbeddingEngine:
        inst = cls._instances.get(model_name)
        if inst is None:
            with cls._class_lock:
                inst = cls._instances.get(model_name)
                if inst is None:
                    if isinstance(cache_size, bool) or not isinstance(cache_size, int) or cache_size < 1:
                        raise ValueError("cache_size must be a positive integer")
                    inst = super().__new__(cls)
                    inst._model_name = model_name
                    inst._model = None
                    inst._backend = None
                    inst._backend_error = None
                    inst._cache = OrderedDict()
                    inst._cache_size = cache_size
                    inst._lock = threading.RLock()
                    inst._lexical = LexicalSimilarity()
                    cls._instances[model_name] = inst
        return inst

    def __init__(self, model_name: str = DEFAULT_MODEL, cache_size: int = DEFAULT_CACHE_SIZE) -> None:
        # Idempotent: all state is initialised exactly once in __new__.
        pass

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def backend(self) -> str:
        self._load_backend()
        assert self._backend is not None
        return self._backend

    @property
    def backend_error(self) -> str | None:
        self._load_backend()
        return self._backend_error

    def _loaded(self) -> bool:
        return self._backend is not None

    def _load_backend(self) -> None:
        if self._loaded():
            return
        with self._lock:
            if self._loaded():
                return
            try:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self._model_name)
                self._backend = "sentence-transformers"
            except Exception as exc:  # noqa: BLE001 - any failure => deterministic fallback
                self._model = None
                self._backend_error = type(exc).__name__
                self._backend = "lexical"

    def cache_len(self) -> int:
        with self._lock:
            return len(self._cache)

    def _cache_get(self, text: str) -> Any:
        with self._lock:
            vec = self._cache.get(text)
            if vec is not None:
                self._cache.move_to_end(text)
            return vec

    def _cache_put(self, text: str, vec: Any) -> None:
        with self._lock:
            self._cache[text] = vec
            self._cache.move_to_end(text)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def embed(self, text: str) -> Any:
        self._load_backend()
        if self._model is None:
            raise RuntimeError(_NOVECTOR)
        vec = self._cache_get(text)
        if vec is None:
            vec = self._model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
            self._cache_put(text, vec)
        return vec

    def embed_batch(self, texts: list[str]) -> Any:
        import numpy as np

        self._load_backend()
        if self._model is None:
            raise RuntimeError(_NOVECTOR)
        found = {t: self._cache_get(t) for t in dict.fromkeys(texts)}
        missing = [t for t, v in found.items() if v is None]
        if missing:
            vecs = self._model.encode(missing, convert_to_numpy=True, normalize_embeddings=True)
            for t, v in zip(missing, vecs):
                found[t] = v
                self._cache_put(t, v)
        return np.stack([found[t] for t in texts])

    def best_similarity(self, query: str, candidates: list[str]) -> float:
        if not candidates:
            return 0.0
        self._load_backend()
        if self._model is None:
            return self._lexical.best_similarity(query, candidates)
        import numpy as np

        return float(np.max(np.dot(self.embed_batch(candidates), self.embed(query))))

    def coverage_score(self, expected: list[str], actual: list[str]) -> tuple[float, list[dict[str, Any]]]:
        self._load_backend()
        if self._model is None:
            return self._lexical.coverage_score(expected, actual)
        if not expected:
            return 1.0, []
        if not actual:
            return 0.0, [{"expected": e, "best_sim": 0.0, "matched": False} for e in expected]
        matches, sims = [], []
        for exp in expected:
            best = self.best_similarity(exp, actual)
            sims.append(best)
            matches.append(
                {"expected": exp, "best_sim": round(best, 3), "matched": best >= SEMANTIC_STEP_MATCH_THRESHOLD}
            )
        return sum(sims) / len(sims), matches

    def cross_check(
        self, data_fields: dict[str, Any], reasoning_steps: list[str], threshold: float = 0.25
    ) -> tuple[bool, list[dict[str, Any]], float]:
        self._load_backend()
        if self._model is None:
            return self._lexical.cross_check(data_fields, reasoning_steps, threshold)

        def name_score(name: str, steps: list[str], _pool: set[str]) -> float:
            return self.best_similarity(" ".join(content_tokens(name)), steps)

        return field_grounding(data_fields, reasoning_steps, name_score, FIELD_SIMILARITY_THRESHOLD, threshold)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    @classmethod
    def reset_instance(cls) -> None:
        with cls._class_lock:
            cls._instances.clear()
