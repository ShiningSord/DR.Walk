"""Apple Metal / CPU native backend for Track 1 (3D Anisotropic-Box Moving Dirichlet & DiffWoS)."""

from .dirichlet_backend import (
    AnisoBSpline3D,
    AnisoDirichletProblem,
    DirichletLBVH,
    DirichletMetalError,
    DirichletWalkStats,
    cross_fit_dirichlet_cv,
    ensure_metal_built,
    sd_box_primal_cv,
    sd_box_primal_walks,
    sd_device_info,
    sd_diffwos_splat,
    sd_lbvh_offset,
    sd_spline_eval,
    sd_surface_nd_cv,
    sd_surface_nd_walks,
)

__all__ = [
    "AnisoBSpline3D",
    "AnisoDirichletProblem",
    "DirichletLBVH",
    "DirichletMetalError",
    "DirichletWalkStats",
    "cross_fit_dirichlet_cv",
    "ensure_metal_built",
    "sd_box_primal_cv",
    "sd_box_primal_walks",
    "sd_device_info",
    "sd_diffwos_splat",
    "sd_lbvh_offset",
    "sd_spline_eval",
    "sd_surface_nd_cv",
    "sd_surface_nd_walks",
]
