"""Thin, leakage-safe adapters for the frozen external baseline run."""

from .sclinear import ScLinearConfig, ScLinearResult, fit_predict

__all__ = ["ScLinearConfig", "ScLinearResult", "fit_predict"]
