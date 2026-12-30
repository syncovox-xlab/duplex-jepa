"""Duplex-JEPA (v0.1.0): Causal Action-Conditioned Disentangled Audio-JEPA."""

from .config import DuplexJEPAConfig
from .model import DuplexJEPA

__version__ = "0.1.0"
__all__ = ["DuplexJEPAConfig", "DuplexJEPA", "__version__"]
