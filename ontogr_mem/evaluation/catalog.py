"""Collect the checked-in gold cases."""

import importlib
import pkgutil

from ontogr_mem.evaluation import cases


class GoldCaseCatalog:
    """Find every case list in the case package.

    A case module exposes its cases as lists named ``*_CASES``.
    """

    def load(self) -> list[dict[str, object]]:
        """Return the cases of every module, in module and list name order."""
        loaded: list[dict[str, object]] = []
        for module in sorted(
            pkgutil.iter_modules(cases.__path__), key=lambda item: item.name
        ):
            if module.name.startswith("_"):
                continue
            namespace = vars(importlib.import_module(f"{cases.__name__}.{module.name}"))
            for name in sorted(namespace):
                if name.endswith("_CASES"):
                    loaded.extend(namespace[name])
        return loaded
