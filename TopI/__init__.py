"""TopI: tabular-to-image (T2I) transformations with correlation-preserving
feature layouts on grids.  ``TopI.core.TopI(smacof=False)`` gives TopI;
``smacof=True`` gives TOI.  The high-level entry point is
``TopI.core.run_pipeline``.
"""
from . import core
from .core import TOPI_VERSION, TopI, run_pipeline

__all__ = ['core', 'TOPI_VERSION', 'TopI', 'run_pipeline']
__version__ = TOPI_VERSION
