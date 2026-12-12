"""Per-agent context projection (Context Engineering), new in CJSON 5.4.

A ContextSpec declares which parts of the shared state a role needs (required
paths, prioritised optional paths, optionally the last delta) and an optional
strict token budget. ContextProjector (and the project_context methods of
StateStore / CJSONPipeline / SharedCJSONPipeline) turn a state into an
immutable ProjectedContext that is ready to be put in an LLM prompt.

Guarantees

* Cost is O(|selected paths|): the state is never scanned or copied as a whole;
  wildcards only enumerate the children of the node they are applied to.
* The result is an isolated copy; the source state is never mutated or aliased.
* max_tokens is never exceeded silently: optional parts are dropped from the
  lowest priority up, and a ValueError is raised if the required part alone
  does not fit (fail closed).
* The token count is measured on the exact text returned by
  ProjectedContext.to_prompt_block().
* Paths are plain data (dotted keys, "*" = every child of an object); nothing
  is evaluated. Arrays are atomic leaves; keys that contain "." or are
  literally "*" cannot be addressed.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

DELTA_KEY = "_delta"
MAX_PATH_SEGMENTS = 64
MAX_PATH_CHARS = 512
DEFAULT_ENCODING = "cl100k_base"

_MISSING: Any = object()
_Entry = tuple[tuple[str, ...], Any]


# --------------------------------------------------------------------------- paths


@lru_cache(maxsize=4096)
def parse_path(path: str) -> tuple[str, ...]:
    """Validate a dotted path and return its segments ("*" is a wildcard)."""
    if not isinstance(path, str):
        raise ValueError("context paths must be strings")  # noqa: TRY004 - ValueError contract
    if not path or len(path) > MAX_PATH_CHARS:
        raise ValueError(f"context path must be 1..{MAX_PATH_CHARS} characters")
    segments = tuple(path.split("."))
    if len(segments) > MAX_PATH_SEGMENTS:
        raise ValueError(f"context path has more than {MAX_PATH_SEGMENTS} segments")
    for seg in segments:
        if not seg or seg != seg.strip() or not seg.isprintable():
            raise ValueError(f"malformed context path {path!r}: empty, padded or non-printable segment")
        if "*" in seg and seg != "*":
            raise ValueError(f"malformed context path {path!r}: '*' must be a whole segment")
    return segments


def _clone(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clone(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone(v) for v in value]
    return value


def _resolve(state: dict[str, Any], segments: tuple[str, ...]) -> list[_Entry]:
    """Matches of segments in state (references, not copies), in sorted-key order."""
    out: list[_Entry] = []

    def walk(node: Any, idx: int, trail: tuple[str, ...]) -> None:
        if idx == len(segments):
            out.append((trail, node))
            return
        if not isinstance(node, dict):
            return
        seg = segments[idx]
        if seg == "*":
            for key in sorted(node):
                walk(node[key], idx + 1, (*trail, key))
        else:
            child = node.get(seg, _MISSING)
            if child is not _MISSING:
                walk(child, idx + 1, (*trail, seg))

    walk(state, 0, ())
    return out


# ------------------------------------------------------------------- token counting

_COUNTERS: dict[str, Callable[[str], int] | None] = {}
_COUNTERS_LOCK = threading.Lock()


def estimate_tokens(text: str) -> int:
    """Deterministic upper-bound token estimate used when tiktoken is unavailable.

    One token per UTF-8 byte. A byte-level BPE vocabulary (cl100k_base, o200k_base)
    never emits more tokens than bytes, so this never under-counts; it
    over-counts typical JSON by roughly 3-4x (measured in the 5.4 projection benchmark and example).
    Install the "tokenizer" extra for the exact count.
    """
    return len(text.encode("utf-8"))


def _reset_token_counter_cache() -> None:
    with _COUNTERS_LOCK:
        _COUNTERS.clear()


def _load_tiktoken_counter(encoding: str) -> Callable[[str], int] | None:
    try:
        import tiktoken

        enc = tiktoken.get_encoding(encoding)
    except Exception:  # noqa: BLE001 - missing package, unknown encoding, offline BPE download...
        return None
    return lambda text: len(enc.encode_ordinary(text))


def _get_counter(encoding: str) -> tuple[Callable[[str], int], str]:
    with _COUNTERS_LOCK:
        if encoding not in _COUNTERS:
            _COUNTERS[encoding] = _load_tiktoken_counter(encoding)
        counter = _COUNTERS[encoding]
    if counter is None:
        return estimate_tokens, "heuristic"
    return counter, "tiktoken"


# ------------------------------------------------------------------------ data model


def _paths_tuple(value: Any, name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} must be a tuple of path strings")  # noqa: TRY004 - ValueError contract
    seen: dict[str, None] = {}
    for path in value:
        parse_path(path)
        seen[path] = None
    return tuple(seen)


@dataclass(frozen=True)
class ContextSpec:
    """What a role/agent needs from the shared state."""

    role: str
    required_paths: tuple[str, ...]
    optional_paths: tuple[str, ...] = ()
    include_last_delta: bool = False
    max_tokens: int | None = None
    strict_required: bool = False
    tokenizer_encoding: str = DEFAULT_ENCODING

    def __post_init__(self) -> None:
        role = self.role
        if not isinstance(role, str) or not role or not role.isprintable() or role != role.strip():
            raise ValueError("role must be a non-empty printable string without surrounding whitespace")
        required = _paths_tuple(self.required_paths, "required_paths")
        optional = tuple(p for p in _paths_tuple(self.optional_paths, "optional_paths") if p not in required)
        object.__setattr__(self, "required_paths", required)
        object.__setattr__(self, "optional_paths", optional)
        if type(self.include_last_delta) is not bool or type(self.strict_required) is not bool:
            raise ValueError("include_last_delta and strict_required must be booleans")
        budget = self.max_tokens
        if budget is not None and (isinstance(budget, bool) or not isinstance(budget, int) or budget < 1):
            raise ValueError("max_tokens must be a positive integer or None")
        if not isinstance(self.tokenizer_encoding, str) or not self.tokenizer_encoding:
            raise ValueError("tokenizer_encoding must be a non-empty string")


def _dumps(value: Any, indent: int | None) -> str:
    if indent is None:
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False)
    return json.dumps(value, indent=indent, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _payload(data: dict[str, Any], last_delta: dict[str, Any] | None) -> dict[str, Any]:
    payload: dict[str, Any] = {"data": data}
    if last_delta is not None:
        payload[DELTA_KEY] = last_delta
    return payload


def _block(role: str, seq: int, data: dict[str, Any], last_delta: dict[str, Any] | None) -> str:
    return f"[context role={role} seq={seq}]\n{_dumps(_payload(data, last_delta), None)}\n[/context]"


@dataclass(frozen=True)
class ProjectedContext:
    """Immutable, isolated, auditable projection of the shared state for one role."""

    role: str
    seq: int
    data: dict[str, Any]
    last_delta: dict[str, Any] | None
    included_paths: tuple[str, ...]
    dropped_paths: tuple[str, ...]
    missing_required: tuple[str, ...]
    token_count: int
    token_budget: int | None
    token_counter_mode: str
    truncated: bool

    def to_json(self, indent: int | None = None) -> str:
        """JSON of {"data": ..., "_delta": ...} ("_delta" only when present)."""
        return _dumps(_payload(self.data, self.last_delta), indent)

    def to_prompt_block(self) -> str:
        """Compact, LLM-readable block; token_count is measured on exactly this text."""
        return _block(self.role, self.seq, self.data, self.last_delta)


# ------------------------------------------------------------------ gather / finalize


@dataclass
class _Gathered:
    required: list[_Entry]
    optional: list[tuple[str, list[_Entry]]]
    missing: tuple[str, ...]


def gather_context(state: dict[str, Any], spec: ContextSpec) -> _Gathered:
    """Copy the selected parts of state (call under the state's lock)."""
    if not isinstance(state, dict):
        raise ValueError("state must be a JSON object (dict)")  # noqa: TRY004 - ValueError contract
    required: list[_Entry] = []
    missing: list[str] = []
    for path in spec.required_paths:
        matches = _resolve(state, parse_path(path))
        if not matches:
            missing.append(path)
        required.extend((p, _clone(v)) for p, v in matches)
    if missing and spec.strict_required:
        raise KeyError(f"required context paths missing for role {spec.role!r}: {', '.join(missing)}")
    optional = [(path, [(p, _clone(v)) for p, v in _resolve(state, parse_path(path))]) for path in spec.optional_paths]
    return _Gathered(required, optional, tuple(missing))


def _assemble(entries: Iterable[_Entry]) -> tuple[dict[str, Any], tuple[str, ...]]:
    data: dict[str, Any] = {}
    full: set[tuple[str, ...]] = set()
    included: list[str] = []
    for path, value in entries:
        if any(path[:i] in full for i in range(1, len(path) + 1)):
            continue  # already covered by an ancestor (or duplicate)
        node = data
        for seg in path[:-1]:
            nxt = node.get(seg)
            if nxt is None:
                nxt = node[seg] = {}
            node = nxt
        node[path[-1]] = value  # a later, broader path replaces earlier partial copies
        full.add(path)
        included.append(".".join(path))
    return data, tuple(dict.fromkeys(included))


def finalize_context(
    spec: ContextSpec, seq: int, gathered: _Gathered, last_delta: dict[str, Any] | None
) -> ProjectedContext:
    """Apply the token budget to gathered parts and build the immutable result."""
    count, mode = _get_counter(spec.tokenizer_encoding)
    budget = spec.max_tokens

    def measure(entries: list[_Entry], delta: dict[str, Any] | None) -> tuple[dict[str, Any], tuple[str, ...], int]:
        data, included = _assemble(entries)
        return data, included, count(_block(spec.role, seq, data, delta))

    present = [(path, ents) for path, ents in gathered.optional if ents]
    delta_cand = _clone(last_delta) if spec.include_last_delta and last_delta is not None else None
    dropped: list[str] = []
    delta_kept: dict[str, Any] | None = delta_cand

    # Fast path (single token count): everything requested fits, or there is no budget.
    entries = list(gathered.required)
    for _, ents in present:
        entries.extend(ents)
    data, included, tokens = measure(entries, delta_cand)
    if budget is not None and tokens > budget:
        # Slow path: keep the highest-priority prefix that fits; the rest is dropped.
        entries = list(gathered.required)
        data, included, tokens = measure(entries, None)
        if tokens > budget:
            raise ValueError(
                f"required context for role {spec.role!r} needs {tokens} tokens, exceeding max_tokens={budget}"
            )
        delta_kept = None
        if delta_cand is not None:
            d2, i2, t2 = measure(entries, delta_cand)
            if t2 <= budget:
                delta_kept, data, included, tokens = delta_cand, d2, i2, t2
            else:
                dropped.append(DELTA_KEY)
        for idx, (_, ents) in enumerate(present):
            d2, i2, t2 = measure([*entries, *ents], delta_kept)
            if t2 > budget:
                dropped.extend(path for path, _ in present[idx:])
                break
            entries.extend(ents)
            data, included, tokens = d2, i2, t2

    return ProjectedContext(
        role=spec.role,
        seq=seq,
        data=data,
        last_delta=delta_kept,
        included_paths=included,
        dropped_paths=tuple(dropped),
        missing_required=gathered.missing,
        token_count=tokens,
        token_budget=budget,
        token_counter_mode=mode,
        truncated=bool(dropped),
    )


# ------------------------------------------------------------------- readable delta


def readable_delta(patch: Any) -> dict[str, Any]:
    """Readable view of a compact patch: {"set": {"a.b": v}, "delete": ["c"]}.

    Values are copied, so the result never aliases patch.
    """
    sets: dict[str, Any] = {}
    deletes: list[str] = []

    def walk(node: Sequence[Any], prefix: str) -> None:
        if not node:
            return
        node_sets = node[0] if len(node) > 0 else {}
        node_deletes = node[1] if len(node) > 1 else []
        node_nested = node[2] if len(node) > 2 else {}
        deletes.extend(prefix + key for key in node_deletes)
        for key, value in node_sets.items():
            sets[prefix + key] = _clone(value)
        for key, child in node_nested.items():
            walk(child, f"{prefix}{key}.")

    walk(patch, "")
    out: dict[str, Any] = {}
    if sets:
        out["set"] = sets
    if deletes:
        out["delete"] = deletes
    return out


# ------------------------------------------------------------------------ projector


class ContextProjector:
    """Registry of reusable role profiles plus on-the-fly projection."""

    def __init__(self) -> None:
        self._specs: dict[str, ContextSpec] = {}
        self._lock = threading.Lock()

    @property
    def roles(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._specs)

    def register(self, spec: ContextSpec, *, replace: bool = False) -> None:
        if not isinstance(spec, ContextSpec):
            raise TypeError("spec must be a ContextSpec")
        with self._lock:
            if spec.role in self._specs and not replace:
                raise ValueError(f"role {spec.role!r} is already registered (pass replace=True)")
            self._specs[spec.role] = spec

    def get(self, role: str) -> ContextSpec:
        with self._lock:
            try:
                return self._specs[role]
            except KeyError:
                raise KeyError(f"unknown role {role!r}") from None

    def project(
        self,
        state: Mapping[str, Any],
        spec: ContextSpec | str,
        *,
        seq: int = 0,
        last_delta: dict[str, Any] | None = None,
    ) -> ProjectedContext:
        """Project state for spec (or a registered role name)."""
        if isinstance(spec, str):
            spec = self.get(spec)
        elif not isinstance(spec, ContextSpec):
            raise TypeError("spec must be a ContextSpec or a registered role name")
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        if last_delta is not None and not isinstance(last_delta, dict):
            raise ValueError("last_delta must be an object or None")
        if not isinstance(state, dict):
            raise ValueError("state must be a JSON object (dict)")  # noqa: TRY004 - ValueError contract
        return finalize_context(spec, seq, gather_context(state, spec), last_delta)
