# Spot Cow Two-Layer Robin Inversion & Walk-on-Spheres Baselines

Self-contained benchmark suite for **Appendix D.3** (3D Two-Layer Multi-Material Moving-Robin Spot Cow, Fig. 11, Table 5) and **Appendix D.4** (Equal-Engine Baselines against DiffWoS and DWoSt, Fig. 12, Table 6) of **DR.Walk**.

All experiments in this suite use physics-based coarse FVM / boundary-harmonic priors — **zero pretrained neural checkpoints** are required.

---

## Subpackages

### 1. `spot_robin/` — 3D Two-Layer Multi-Material Robin Spot Cow (App. D.3, Fig. 11, Table 5)
Simultaneous 4-target shape-blind inversion from an isotropic volume-matched sphere (`init_sphere.obj`) using only `6 x 32 x 32` outer-box Robin observations (`data/u_ref_spot.npz`), jointly optimizing:
- **Shape**: Moving-Robin 3D Spot Cow mesh (`drwalk.mesh_opt` LargeSteps + VectorAdam + isotropic remeshing)
- **Volumetric heater**: Layer-0 cylinder `(q_cyl, cyl_cx, cyl_cy, cyl_r)`
- **Material interface**: Baseplate conductivity `k1` (`z_int = -0.300`) via Green-reduced interface adjoint
- **Robin BC**: Cow transfer coefficient `h_cow` (zero extra walks)

| Method (Equal-Clock / Ceiling) | Blind $\mathcal{J}$ ($\downarrow$) | $\mathrm{IoU}_{128}$ ($\uparrow$) | $q_{\mathrm{cyl}}$ (GT 115) | $k_1$ (GT 0.40) | $h_{\mathrm{cow}}$ (GT 30) |
|---|---:|---:|---:|---:|---:|
| Initial Sphere (0 s) | $1.34\times 10^{-1}$ | 0.415 | 70.0 | 1.000 | 15.0 |
| Ours w/o prior (360 s) | $2.69\times 10^{-4}$ | 0.707 | 97.9 | 0.493 | 25.0 |
| **DR.Walk (360 s)** | **$6.01\times 10^{-6}$ (44.7×↓)** | **0.863** | **113.2** | **0.416** | **32.1** |
| **DR.Walk Ceiling (720 s)** | **$1.32\times 10^{-6}$** | **0.868** | **114.9** | **0.410** | **32.0** |

### 2. `baselines/` — Equal-Engine Comparisons vs. DiffWoS & DWoSt (App. D.4, Fig. 12, Table 6)
- **`baselines/track1_diffwos/`** (Track 1 — 3D Moving-Dirichlet Spot Cow, DiffWoS home turf, 600 s):
  - Native Metal engine (`libspot_dirichlet_metal.dylib`) implementing DiffWoS (Miller et al., 2024), DR.Walk w/o prior (Eq. 15 curvature correction), and DR.Walk + coarse cut-cell FVM prior.
  - Locked results (600 s equal-clock): DiffWoS blind MSE $1.21\times 10^{-6}$ (IoU 0.853, CD 7.5 mm) vs. DR.Walk w/o prior $9.70\times 10^{-7}$ (IoU 0.869, CD 6.8 mm) vs. **DR.Walk + FVM prior $6.62\times 10^{-8}$ (18.3×↓, IoU 0.888, CD 6.0 mm)**.
- **`baselines/track2_dwost_fish/`** (Track 2 — 2D Insulating-Neumann Fish, DWoSt home turf, $\sigma = 0$):
  - Multi-threaded C++17 engine (`libtrack2_fish.dylib`) comparing DWoSt (Yu et al., 2025), DR.Walk w/o prior (Eq. 12 tangential weak form), and DR.Walk + coarse harmonic boundary prior on both 3-DOF registration and 21-DOF free-form sculpting against spectral Nystrom BEM ground truth.

---

## Quick Start

```bash
# 1. Fast end-to-end smoke check (builds all 3 native libs + runs smoke steps for all 3 tracks)
bash reproduce.sh --mode smoke

# 2. Render publication figures (Fig. 11a, Fig. 11b, Fig. 12) from locked data
bash reproduce.sh --mode render

# 3. Full benchmark reproductions
bash reproduce.sh --mode spot-robin
bash reproduce.sh --mode track1
bash reproduce.sh --mode track2
```

Use `--backend cpu` if running without Apple Metal GPU access.
