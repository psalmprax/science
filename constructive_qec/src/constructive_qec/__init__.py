"""Independent constructive-universe prototype for small CSS QEC discovery.

This package deliberately has no dependency on APEDP. It constructs finite
CSS-code worlds, explores hardware-to-code assignments, and reports exact
code-capacity scores for the supported independent X/Z Pauli model.
"""
from .core import CSSCode, build_product_code, evaluate_code_capacity, validate_css_code
from .search import search

__all__ = ["CSSCode", "build_product_code", "evaluate_code_capacity", "search", "validate_css_code"]
