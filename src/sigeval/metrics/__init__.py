"""Built-in metrics. Importing this package registers all of them."""

from sigeval.metrics import grounding, judge, lexical, operational, retrieval
from sigeval.metrics.base import Metric, available, build_metric, register

__all__ = [
    "Metric",
    "available",
    "build_metric",
    "grounding",
    "judge",
    "lexical",
    "operational",
    "register",
    "retrieval",
]
