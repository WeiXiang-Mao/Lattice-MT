"""Lattice-MT inference for heterogeneous tabular targets."""

from .__about__ import __version__
from ._sklearn import LatticeMT
from ._sklearn.lattice_preprocessing.catalog import resolve_recipe
from ._sklearn.multi_output_inference import MultiTargetPrediction, TargetMatrix

__all__ = ["LatticeMT", "MultiTargetPrediction", "TargetMatrix", "resolve_recipe"]
