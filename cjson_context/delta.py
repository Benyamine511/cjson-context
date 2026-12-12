"""Compact recursive delta codec (``tree_v1``) for CJSON.

Wire representation of a patch node (positional, user-collision free)::

    [sets_object, optional_deleted_keys, optional_nested_object_patches]

Arrays are atomic JSON values. Object keys are sorted for deterministic output.

5.3 adds two O(|delta|) primitives used by the pipeline and receivers:

* :meth:`DeltaEncoder.encode_contribution` derives the canonical patch
  directly from an incremental contribution (+ delete paths) without
  materialising/copying/comparing the whole state;
* :meth:`DeltaDecoder.apply_in_place` applies a validated patch to a state
  with an undo log (atomic: any error rolls the state back).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

MAX_VALUE_DEPTH = 128
MAX_PATCH_DEPTH = 128
MAX_OBJECT_KEYS = 100_000
MAX_ARRAY_ITEMS = 100_000

_MISSING: Any = object()


class DeltaError(ValueError):
    pass


def _validate_json_value(value: Any, path: str = "$", depth: int = 0) -> None:
    if depth > MAX_VALUE_DEPTH:
        raise DeltaError(f"Maximum JSON nesting depth exceeded at {path}")
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DeltaError(f"Non-finite number at {path}")
        return
    if isinstance(value, list):
        if len(value) > MAX_ARRAY_ITEMS:
            raise DeltaError(f"Too many array items at {path}")
        for i, item in enumerate(value):
            _validate_json_value(item, f"{path}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        if len(value) > MAX_OBJECT_KEYS:
            raise DeltaError(f"Too many object keys at {path}")
        for key, item in value.items():
            if not isinstance(key, str):
                raise DeltaError(f"Object key at {path} must be a string")
            _validate_json_value(item, f"{path}.{key}", depth + 1)
        return
    raise DeltaError(f"Unsupported JSON value at {path}: {type(value).__name__}")


def _validate_state(state: Any) -> None:
    if not isinstance(state, dict):
        raise DeltaError("CJSON state root must be an object")
    _validate_json_value(state)


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's cross-type numeric coercion.

    ``True == 1``, ``1 == 1.0`` and ``0.0 == -0.0`` in Python, but those
    values have different JSON representations and must produce an update.
    """
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, float):
        return bool(left == right) and math.copysign(1.0, left) == math.copysign(1.0, right)
    return bool(left == right)


def _node_parts(node: list[Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    sets: dict[str, Any] = node[0] if len(node) > 0 else {}
    deletes: list[str] = node[1] if len(node) > 1 else []
    nested: dict[str, Any] = node[2] if len(node) > 2 else {}
    return sets, deletes, nested


def _make_node(sets: dict[str, Any], deletes: list[str], nested: dict[str, list[Any]]) -> list[Any]:
    if not sets and not deletes and not nested:
        return []
    node: list[Any] = [sets]
    if deletes or nested:
        node.append(deletes)
    if nested:
        node.append(nested)
    return node


class _Pending:
    """Mutable patch node bound to the old subtree it modifies."""

    __slots__ = ("deletes", "depth", "nested", "old", "sets")

    def __init__(self, old: dict[str, Any], depth: int) -> None:
        if depth > MAX_PATCH_DEPTH:
            raise DeltaError("Maximum delta nesting depth exceeded")
        self.old = old
        self.depth = depth
        self.sets: dict[str, Any] = {}
        self.deletes: set[str] = set()
        self.nested: dict[str, _Pending] = {}

    def merge(self, contribution: dict[str, Any]) -> None:
        for key, value in contribution.items():
            old = self.old.get(key, _MISSING)
            if isinstance(value, dict) and isinstance(old, dict):
                child = _Pending(old, self.depth + 1)
                if value:
                    child.merge(value)
                else:  # an empty object replaces the old object
                    child.deletes = set(old)
                self.nested[key] = child
            elif old is _MISSING or not _json_equal(old, value):
                _validate_json_value(value, key, self.depth + 1)
                self.sets[key] = copy.deepcopy(value)

    def delete(self, path: Sequence[str]) -> None:
        key, rest = path[0], path[1:]
        if not rest:
            if key in self.sets:
                del self.sets[key]
                if key in self.old:
                    self.deletes.add(key)
            elif key in self.nested:
                del self.nested[key]
                self.deletes.add(key)
            elif key in self.old:
                self.deletes.add(key)
            return
        if key in self.sets:
            _delete_plain(self.sets[key], rest)
        elif key in self.nested:
            self.nested[key].delete(rest)
        elif key not in self.deletes and isinstance(self.old.get(key), dict):
            child = _Pending(self.old[key], self.depth + 1)
            self.nested[key] = child
            child.delete(rest)

    def to_patch(self) -> list[Any]:
        nested: dict[str, list[Any]] = {}
        for key in sorted(self.nested):
            child = self.nested[key].to_patch()
            if child:
                nested[key] = child
        added = sum(1 for k in self.sets if k not in self.old)
        if len(self.old) - len(self.deletes) + added > MAX_OBJECT_KEYS:
            raise DeltaError("Too many object keys after contribution")
        return _make_node({k: self.sets[k] for k in sorted(self.sets)}, sorted(self.deletes), nested)


def _delete_plain(value: Any, path: Sequence[str]) -> None:
    parent = value
    for key in path[:-1]:
        if not isinstance(parent, dict) or not isinstance(parent.get(key), dict):
            return
        parent = parent[key]
    if isinstance(parent, dict):
        parent.pop(path[-1], None)


class DeltaEncoder:
    @staticmethod
    def encode(prev_state: dict[str, Any], new_state: dict[str, Any]) -> list[Any]:
        """Canonical patch between two complete states (O(|state|))."""
        _validate_state(prev_state)
        _validate_state(new_state)

        def walk(old: dict[str, Any], new: dict[str, Any], depth: int = 0) -> list[Any]:
            if depth > MAX_PATCH_DEPTH:
                raise DeltaError("Maximum delta nesting depth exceeded")
            sets: dict[str, Any] = {}
            nested: dict[str, list[Any]] = {}
            deletes = sorted(old.keys() - new.keys())
            for key in sorted(new):
                if key not in old:
                    sets[key] = copy.deepcopy(new[key])
                    continue
                before, after = old[key], new[key]
                if _json_equal(before, after):
                    continue
                if isinstance(before, dict) and isinstance(after, dict):
                    child = walk(before, after, depth + 1)
                    if child:
                        nested[key] = child
                else:
                    sets[key] = copy.deepcopy(after)
            return _make_node(sets, deletes, nested)

        return walk(prev_state, new_state)

    @staticmethod
    def encode_contribution(
        state: dict[str, Any],
        contribution: dict[str, Any],
        delete_paths: Sequence[Sequence[str]] = (),
    ) -> list[Any]:
        """Canonical patch for ``merge(state, contribution)`` then ``delete_paths``.

        Equivalent to ``encode(state, merged)`` (property-tested on 10,000
        random cases) but costs O(|contribution| + |delete_paths|) instead of
        O(|state|): only touched keys are visited. Merge semantics: non-empty
        objects merge recursively into existing objects; any other value
        (including ``{}``) replaces. ``state`` is never mutated.
        """
        if not isinstance(contribution, dict):
            raise DeltaError("Contribution must be an object")
        root = _Pending(state, 0)
        root.merge(contribution)
        for path in delete_paths:
            if not isinstance(path, (list, tuple)) or not path or any(not isinstance(k, str) for k in path):
                raise DeltaError("delete_paths entries must be non-empty string paths")
            root.delete(path)
        return root.to_patch()

    @staticmethod
    def is_i_frame_needed(seq: int, last_i_frame_seq: int, force_interval: int = 250) -> bool:
        if isinstance(seq, bool) or not isinstance(seq, int) or seq < 1:
            raise ValueError("seq must be a positive integer")
        if isinstance(last_i_frame_seq, bool) or not isinstance(last_i_frame_seq, int) or last_i_frame_seq < 0:
            raise ValueError("last_i_frame_seq must be a non-negative integer")
        if isinstance(force_interval, bool) or not isinstance(force_interval, int) or force_interval < 1:
            raise ValueError("force_interval must be positive")
        return seq - last_i_frame_seq >= force_interval


class DeltaDecoder:
    @staticmethod
    def validate(patch: Any, depth: int = 0) -> list[Any]:
        """Validate structure and values; set values are depth-checked at their real nesting."""
        if depth > MAX_PATCH_DEPTH:
            raise DeltaError("Maximum delta nesting depth exceeded")
        if patch == []:
            return []
        if not isinstance(patch, list) or not 1 <= len(patch) <= 3:
            raise DeltaError("A compact delta node must contain [sets, optional deletes, optional nested]")
        sets, deletes, nested = _node_parts(patch)
        if not isinstance(sets, dict) or not isinstance(deletes, list) or not isinstance(nested, dict):
            raise DeltaError("Invalid compact delta node types")
        if (len(patch) == 1 and not sets) or (len(patch) == 2 and not deletes) or (len(patch) == 3 and not nested):
            raise DeltaError("Non-canonical compact delta node; trailing empty components must be omitted")
        if len(sets) + len(deletes) + len(nested) > MAX_OBJECT_KEYS:
            raise DeltaError("Too many operations in compact delta node")
        seen: set[str] = set()
        for key in deletes:
            if not isinstance(key, str) or key in seen:
                raise DeltaError("Delete keys must be unique strings")
            seen.add(key)
        for key, value in sets.items():
            if not isinstance(key, str):
                raise DeltaError("Object key must be a string")
            if key in seen:
                raise DeltaError("A key cannot be both set and deleted")
            seen.add(key)
            _validate_json_value(value, key, depth + 1)
        for key, child in nested.items():
            if not isinstance(key, str) or key in seen:
                raise DeltaError("A key has conflicting delta operations")
            if child == []:
                raise DeltaError("Empty nested patches are redundant and invalid")
            DeltaDecoder.validate(child, depth + 1)
        return patch

    @staticmethod
    def apply_in_place(state: dict[str, Any], patch: Any) -> None:
        """Validate then apply ``patch`` to ``state`` in O(|patch|), atomically.

        Set values are deep-copied (the state never aliases the patch). On any
        error every change is rolled back and ``DeltaError`` is raised.
        """
        DeltaDecoder.validate(patch)
        undo: list[tuple[dict[str, Any], str, Any]] = []

        def put(target: dict[str, Any], key: str, value: Any) -> None:
            undo.append((target, key, target.get(key, _MISSING)))
            if value is _MISSING:
                target.pop(key, None)
            else:
                target[key] = value

        def apply_node(target: dict[str, Any], node: list[Any]) -> None:
            if not node:
                return
            sets, deletes, nested = _node_parts(node)
            for key in deletes:
                if key in target:
                    put(target, key, _MISSING)
            for key, value in sets.items():
                put(target, key, copy.deepcopy(value))
            if len(target) > MAX_OBJECT_KEYS:
                raise DeltaError("Too many object keys after patch")
            for key, child in nested.items():
                sub = target.get(key)
                if not isinstance(sub, dict):
                    raise DeltaError(f"Nested patch parent {key!r} is missing or not an object")
                apply_node(sub, child)

        try:
            apply_node(state, patch)
        except BaseException:
            for target, key, old in reversed(undo):
                if old is _MISSING:
                    target.pop(key, None)
                else:
                    target[key] = old
            raise

    @staticmethod
    def apply(state: dict[str, Any], patch: Any) -> dict[str, Any]:
        """Functional apply: returns a new state, never mutates ``state``."""
        _validate_state(state)
        result = copy.deepcopy(state)
        DeltaDecoder.apply_in_place(result, patch)
        return result

    @staticmethod
    def detect_gap(expected_seq: int, received_seq: int) -> bool:
        return received_seq > expected_seq
