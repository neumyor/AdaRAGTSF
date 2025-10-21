from __future__ import annotations

from typing import Callable, Dict


class Registry:
    """Simple name->callable registry for pluggable components."""

    def __init__(self) -> None:
        self._fns: Dict[str, Callable] = {}

    def register(self, name: str, factory: Callable) -> None:
        if name in self._fns:
            raise ValueError(f"Duplicate registration: {name}")
        self._fns[name] = factory

    def get(self, name: str) -> Callable:
        if name not in self._fns:
            raise KeyError(f"No component registered as {name}")
        return self._fns[name]


# Global registries per component family
VECTORIZER_REGISTRY = Registry()
RETRIEVAL_REGISTRY = Registry()


