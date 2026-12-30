"""dynamic-lost-sales-inventory-opt: Exact C++17 Lost-Sales MDP, CBS/COP/TBS & Censored Learning."""

from .backend import CPP_AVAILABLE, active_backend

__version__ = "1.0.0"
__all__ = ["CPP_AVAILABLE", "active_backend", "__version__"]
