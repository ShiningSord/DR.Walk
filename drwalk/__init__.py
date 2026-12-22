"""DR.Walk: Differentiable Residual Walks Beyond Surrogate Bias.

Core reusable primitives shared across experiments:
  - ``drwalk.metal``: Native Apple Metal 3D four-physics WoSt/Walkin' Robin engine & LBVH
  - ``drwalk.cv_stats``: Cross-fitted & sample-split control variates, U-statistics, Catoni/Bernstein CIs
  - ``drwalk.sobolev_lift``: Biharmonic DCT-II Sobolev filter & cardinal cubic B-spline lifting
  - ``drwalk.mesh_opt``: LargeSteps preconditioning, VectorAdam, Botsch-Kobbelt remeshing, guards
  - ``drwalk.fast_sdf``: GPU Metal LBVH Fast-SDF autograd & exact Envelope-Theorem fallback
  - ``drwalk.viz_style``: Shared publication matplotlib typography & color palette
"""

from __future__ import annotations

__version__ = "0.1.0"

from .cv_stats import (
    SequentialInterval,
    anytime_valid_stopping,
    catoni_m_estimator,
    catoni_m_estimator_ci,
    empirical_bernstein_ci,
    estimate_beta_pilot,
    fit_beta,
    grad_u_stat,
    gradient_variance,
    kfold_crossfit_control,
    pilot_variance_upper,
    sample_split_cv,
    squared_loss_u_stat,
    student_t_ci,
)
from .sobolev_lift import dct2_filter_3d, lift_spline3d

__all__ = [
    "__version__",
    "SequentialInterval",
    "anytime_valid_stopping",
    "catoni_m_estimator",
    "catoni_m_estimator_ci",
    "dct2_filter_3d",
    "empirical_bernstein_ci",
    "estimate_beta_pilot",
    "fit_beta",
    "grad_u_stat",
    "gradient_variance",
    "kfold_crossfit_control",
    "lift_spline3d",
    "pilot_variance_upper",
    "sample_split_cv",
    "squared_loss_u_stat",
    "student_t_ci",
]
