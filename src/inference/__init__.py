"""
src/inference/__init__.py

Public API for the inference layer (Phases 2, 3, and 4).
"""

from src.inference.tools import FinancialTools
from src.inference.agent import FinancialAgent, MaxIterationsError, AgentResult
from src.inference.trust import TrustLayer, TrustResult
from src.inference.formatter import ResponseFormatter

__all__ = [
    "FinancialTools",
    "FinancialAgent",
    "MaxIterationsError",
    "AgentResult",
    "TrustLayer",
    "TrustResult",
    "ResponseFormatter",
]
