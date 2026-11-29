from typing import Any, Protocol


class ModelLoader(Protocol):
    def load(self) -> Any: ...
