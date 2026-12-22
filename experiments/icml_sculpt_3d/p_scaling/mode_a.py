"""Profile dense forward-mode (Mode A) cubic-spline O(p) workload on real walk sites."""

from __future__ import annotations

from functools import lru_cache
from statistics import median
from time import perf_counter

import numpy as np
import torch

from .metal.backend import _prefilter, box_primal_walks, lbvh_query
from .physics import G, METAL_DIR, grid_points, oriented_sdf


def _replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError("Metal walk kernel changed at a Mode A profiling site")
    return source.replace(old, new)


def _require_mps_compile_shader() -> None:
    if not torch.backends.mps.is_available() or not hasattr(torch.mps, "compile_shader"):
        raise RuntimeError(
            "Mode-A dense cubic-spline profiling requires Apple Silicon macOS with "
            "PyTorch MPS `torch.mps.compile_shader` (PyTorch >= 2.8)."
        )


@lru_cache(maxsize=1)
def _shader():
    _require_mps_compile_shader()
    header = "#include <metal_stdlib>\nusing namespace metal;\n" + (METAL_DIR / "sculpt3d_engine.h").read_text(encoding="utf-8")
    source = (METAL_DIR / "sculpt3d_kernels.metal").read_text(encoding="utf-8")
    changes = [
        ("S3UInt steps, failed;\n};", "S3UInt steps, failed; uint3 sites; Vec volume_site; Vec face_site; int face_id;\n};"),
        ("out.c += flux_weight*spline_operator(s,coeff,y,field,active_face ? 0 : p.h,normal*p.k,0);",
         "++out.sites.z; out.face_site = y; out.face_id = face;"),
        ("if (features & Lift) out.c = -spline_value(s,coeff,x,field);", "if (features & Lift) ++out.sites.x;"),
        ("out.c += weight*(spline_value(s,coeff,original,field)-spline_value(s,coeff,x,field));", "out.sites.x += 2;"),
        ("if (features & Lift) out.c += weight*spline_value(s,coeff,x,field);", "if (features & Lift) ++out.sites.x;"),
        ("out.c += local_weight*robin_mass*spline_value(s,coeff,x,field);", "++out.sites.x;"),
        ("out.c += local_weight*mass*spline_operator(s,coeff,y,field,lambda*lambda,Vec(0),-1);",
         "++out.sites.y; out.volume_site = y;"),
    ]
    for old, new in changes:
        source = _replace_once(source, old, new)
    extension = """
kernel void shared_sites(constant S3Problem &p [[buffer(0)]],
                         device const S3Node *nodes [[buffer(1)]],
                         device const S3Triangle *triangles [[buffer(2)]],
                         device uint4 *counts [[buffer(3)]],
                         device float4 *example [[buffer(4)]],
                         constant uint &walks [[buffer(5)]],
                         constant uint &key_lo [[buffer(6)]], constant uint &key_hi [[buffer(7)]],
                         uint i [[thread_position_in_grid]]) {
    const uint cell = i/walks;
    Random rng{i%walks,cell,key_lo,key_hi,8};
    Random jitter = rng;
    jitter.stream += 3;
    const Vec x = box_start(cell,p.resolution,jitter);
    const Walk w = walk(p,empty_spline,nullptr,nullptr,nullptr,nodes,triangles,0,Lift|Mesh,x,rng);
    counts[i] = uint4(w.sites,w.failed);
    example[4*i] = float4(x,w.y);
    example[4*i+1] = float4(w.volume_site,w.sites.y > 0);
    example[4*i+2] = float4(w.face_site,w.sites.z > 0 ? w.face_id : -1);
    example[4*i+3] = float4(0,0,0,w.steps);
}
kernel void dense_operator(constant S3Spline &s [[buffer(0)]],
                           constant S3Problem &p [[buffer(1)]],
                           device const float *coeff [[buffer(2)]],
                           device const float4 *points [[buffer(3)]],
                           device float *out [[buffer(4)]],
                           constant uint &n [[buffer(5)]],
                           constant uint &mode [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
    const uint field = i/n;
    const float4 site = points[i%n];
    if (mode == 0) {
        out[i] = spline_value(s,coeff,site.xyz,field);
    } else if (mode == 1) {
        out[i] = spline_operator(s,coeff,site.xyz,field,p.sigma/p.k,Vec(0),-1);
    } else {
        const int face = int(site.w);
        Vec normal(0);
        normal[face/2] = face_sign(face);
        out[i] = spline_operator(s,coeff,site.xyz,field,p.h,normal*p.k,0);
    }
}
"""
    return torch.mps.compile_shader(header + source + extension)


def _bytes(value):
    return torch.as_tensor(np.frombuffer(value, dtype=np.uint8).copy(), device="mps")


def _channel_coefficients(material, vertices, faces, mesh):
    """Build all vertex-coordinate derivatives of a smooth screened radial lift."""
    pts = grid_points()
    distance = oriented_sdf(vertices, faces, pts, mesh)
    hit = lbvh_query(mesh, pts)
    d = distance.astype(np.float64)
    dep = np.where(d < 0, 0.14 * np.tanh(d / 0.14), d)
    screening = np.sqrt(material.sigma / material.k)
    radial = np.exp(-screening * dep - np.arcsinh(dep / 0.20))
    deriv = -radial * (screening + 1 / np.sqrt(0.20**2 + dep**2))
    deriv *= np.where(d < 0, 1 - np.tanh(d / 0.14)**2, 1)
    direction = np.divide(
        pts - hit["point"], d[:, None],
        out=hit["normal"].copy(), where=np.abs(d[:, None]) > 1e-8,
    )
    weights = -deriv[:, None, None] * hit["barycentric"][:, :, None] * direction[:, None, :]
    channels = (3 * faces[hit["triangle"], :, None] + np.arange(3)).reshape(len(pts), 9)
    weights = weights.reshape(len(pts), 9)
    starts = np.broadcast_to(np.arange(len(pts))[:, None], channels.shape)
    p = len(vertices) * 3
    volume = (G + 2)**3
    coeff = np.empty(p * (volume + 1), dtype=np.float32)
    for first in range(0, p, 48):
        last = min(p, first + 48)
        samples = np.zeros((last - first, len(pts)))
        active = (first <= channels) & (channels < last)
        samples[channels[active] - first, starts[active]] = weights[active]
        samples = samples.reshape(-1, G, G, G)
        center = samples[:, G // 2, G // 2, G // 2].copy()
        packed = samples - center[:, None, None, None]
        for axis in (3, 2, 1):
            packed = _prefilter(packed, axis)
        coeff[first * volume:last * volume] = packed.reshape(-1)
        coeff[p * volume + first:p * volume + last] = center
    return coeff


def profile_mode_a(material, vertices, faces, mesh, *, walks: int = 256, seed: int = 63847591,
                   probes: int | None = None, repeats: int = 5) -> dict[str, object]:
    """Measure O(p) forward-sensitivity dense cubic spline stencil workload on MPS."""
    _require_mps_compile_shader()
    library = _shader()
    p = len(vertices) * 3
    total = 6 * material.resolution**2 * walks
    counts = torch.empty((total, 4), dtype=torch.int32, device="mps")
    examples = torch.empty((total, 4, 4), dtype=torch.float32, device="mps")
    cfg, nodes, triangles = _bytes(material._native()), _bytes(mesh.nodes), _bytes(mesh.triangles)
    start = perf_counter()
    library.shared_sites(cfg, nodes, triangles, counts, examples, walks, seed & 0xFFFFFFFF, seed >> 32, threads=total)
    torch.mps.synchronize()
    capture_time = perf_counter() - start
    hits = examples[:, 0, 3].reshape(-1, walks).sum(dim=1).cpu().numpy()
    observed = counts.sum(dim=0).cpu().numpy()
    if observed[3] or not np.array_equal(hits, box_primal_walks(material, mesh, walks, seed=seed).sums[:, 0]):
        raise RuntimeError("Instrumented Mode A paths diverged from native walk kernel")
    rng = np.random.default_rng(33795)
    candidates = examples.cpu().numpy()
    source_times = {}
    start = perf_counter()
    coeff = _channel_coefficients(material, vertices, faces, mesh)
    lift_time = perf_counter() - start
    start = perf_counter()
    resident = torch.as_tensor(coeff, device="mps")
    torch.mps.synchronize()
    transfer_time = perf_counter() - start
    spline = torch.as_tensor(np.array([G, G, G, p], dtype=np.int32), device="mps")
    if probes is None:
        probes = min(total, max(2048, (8_388_608 + p - 1) // p))
    out = torch.empty(probes * p, dtype=torch.float32, device="mps")
    sample_spline_time = 0.0
    for i, name in enumerate(("value", "screened_volume_operator", "robin_operator")):
        eligible = np.arange(total) if i == 0 else np.flatnonzero(candidates[:, i, 3] >= (1 if i == 1 else 0))
        samples = torch.as_tensor(
            candidates[rng.choice(eligible, probes, replace=probes > len(eligible)), i],
            device="mps",
        )
        for _ in range(4):
            library.dense_operator(spline, cfg, resident, samples, out, probes, i, threads=probes * p)
        torch.mps.synchronize()
        if not torch.isfinite(out).all().item():
            raise RuntimeError("Mode A profiling produced a nonfinite spline value")
        times = []
        per_group = 5
        for _ in range(repeats):
            start = perf_counter()
            for _ in range(per_group):
                library.dense_operator(spline, cfg, resident, samples, out, probes, i, threads=probes * p)
            torch.mps.synchronize()
            times.append((perf_counter() - start) / per_group)
        extrapolated = median(times) * int(observed[i]) / probes
        sample_spline_time += extrapolated
        source_times[name] = {
            "observed_sites": int(observed[i]),
            "measured_sites": probes,
            "measured_site_channel_evaluations": probes * p,
            "wall_s_per_dispatch": times,
            "dispatches_per_timing_group": per_group,
            "projected_full_operator_s": extrapolated,
        }
    return {
        "method": "Projected from measured dense cubic operators on actual shared walk sites",
        "p": p,
        "outer_walks": total,
        "walks_per_cell": walks,
        "exact_site_channel_evaluations": int(observed[:3].sum()) * p,
        "dense_fp32_coefficient_bytes": int(coeff.nbytes),
        "scalar_mode_b_coefficient_bytes": (G + 2)**3 * 4 + 4,
        "cpu_spline_lift_s": lift_time,
        "mps_transfer_s": transfer_time,
        "instrumented_shared_walks_s": capture_time,
        "operator_times": source_times,
        "projected_time_s": sample_spline_time + lift_time + transfer_time + capture_time,
        "includes_walk_and_lift_alongside_projected_stencil_cost": True,
        "scope": "Stencil workload projection. It excludes sensitivity transport reductions and does not time a full Mode A solve.",
    }
