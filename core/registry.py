from __future__ import annotations

from collections.abc import Callable


class Registry(dict[str, Callable]):
    def register(self, name: str) -> Callable:
        def decorator(func: Callable) -> Callable:
            self[name] = func
            return func

        return decorator


COMPONENTS = Registry()
