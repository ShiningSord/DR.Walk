"""Metal 3D Moving-Robin Walk-on-Stars + Control-Variate engine for V100 copper heatsinks."""

from .backend import (
    BSpline3D,
    CVWalkTelemetry,
    HeatsinkProblem,
    MetalError,
    TopSurfaceLBVH,
    WalkTelemetry,
    ensure_metal_built,
    eval_cv_points,
    eval_cv_stencil,
    eval_points,
    eval_spline3d,
    eval_stencil,
    lbvh_ray_dist,
    metal_device_info,
    pack_macros,
)

__all__ = [
    "BSpline3D",
    "CVWalkTelemetry",
    "HeatsinkProblem",
    "MetalError",
    "TopSurfaceLBVH",
    "WalkTelemetry",
    "ensure_metal_built",
    "eval_cv_points",
    "eval_cv_stencil",
    "eval_points",
    "eval_spline3d",
    "eval_stencil",
    "lbvh_ray_dist",
    "metal_device_info",
    "pack_macros",
]
