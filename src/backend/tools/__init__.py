"""Small, explicit data tools used by the RetailIQ chat agent.

Keeping these operations in one package makes it easy to see which project data
the assistant is allowed to read and which forecasting actions it may request.
"""

from .registry import call, catalog

__all__ = ["call", "catalog"]
