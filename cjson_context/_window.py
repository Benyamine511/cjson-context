"""Bounded insertion-ordered set (FIFO eviction) shared by sender and receiver.

Sender and receiver apply exactly the same insertions in the same order, so
their windows stay identical without transmitting eviction events.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from collections.abc import Iterable, Iterator

DEFAULT_REASONING_WINDOW = 500


def json_size(item: str) -> int:
    return len(json.dumps(item, ensure_ascii=False).encode("utf-8"))


def check_window(value: object, name: str = "max_reasoning_history") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class BoundedOrderedSet:
    __slots__ = ("_items", "maxlen", "nbytes")

    def __init__(self, maxlen: int) -> None:
        self.maxlen = check_window(maxlen)
        self._items: OrderedDict[str, int] = OrderedDict()
        #: JSON size of the window as an array (maintained in O(1) per update).
        self.nbytes = 2

    def __contains__(self, item: object) -> bool:
        return item in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def add(self, item: str) -> None:
        if item in self._items:
            return
        size = json_size(item) + 1
        self._items[item] = size
        self.nbytes += size
        if len(self._items) > self.maxlen:
            _, evicted = self._items.popitem(last=False)
            self.nbytes -= evicted

    def extend(self, items: Iterable[str]) -> None:
        for item in items:
            self.add(item)

    def clear(self) -> None:
        self._items.clear()
        self.nbytes = 2

    def as_list(self) -> list[str]:
        return list(self._items)
