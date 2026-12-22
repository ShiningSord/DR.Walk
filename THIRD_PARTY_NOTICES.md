# Third-Party Notices & Benchmark Asset Licenses

Original source code in this repository is licensed under the [MIT License](LICENSE) (Copyright (c) 2026 Zixiao Wang).

Several benchmark suites reference or include derived lightweight assets from third-party datasets, geometry repositories, and published benchmarks. Those third-party assets remain subject to their respective upstream licenses and citation terms below:

---

## 1. PDEBench 2D Darcy Flow Dataset & Pretrained Surrogates (Suite 3: `experiments/pdebench_darcy/`)

- **Upstream Work:** M. Takamoto, T. Praditia, R. Leiteritz, D. MacKinlay, F. Alesiani, D. Pflüger, and M. Niepert, *"PDEBench: An Extensive Benchmark for Scientific Machine Learning"*, NeurIPS 2022 Datasets and Benchmarks Track.
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Upstream DOIs:**
  - Dataset (`2D_DarcyFlow_beta1.0_Train.hdf5`): <https://doi.org/10.18419/darus-2986>
  - Pretrained checkpoints (`2D_DarcyFlow_beta1.0_Train_Unet_PF_1.pt`, `2D_DarcyFlow_beta1.0_Train_FNO.pt`): <https://doi.org/10.18419/darus-2987>
- **Repository Handling & Modifications:**
  - Heavy upstream binaries (`2D_DarcyFlow_beta1.0_Train.hdf5` and official `.pt` checkpoints) are **not** committed into git; they are retrieved or linked locally via `experiments/pdebench_darcy/assets/setup_assets.py` with SHA-256 verification.
  - The lightweight bundled file [`experiments/pdebench_darcy/references/canonical_design_202.npz`](experiments/pdebench_darcy/references/canonical_design_202.npz) is derived from official holdout sample `#202` of `2D_DarcyFlow_beta1.0_Train.hdf5` by extracting the 2x spatially strided `64x64` permeability field (`nu[::2, ::2]`), paired with 16 deterministic Halton interior probe coordinates and SHA-256 provenance metadata for zero-download smoke testing and figure rendering.

## 2. Spot the Cow 3D Surface Mesh (Suite 5: `experiments/spot_cow_and_baselines/`)

- **Upstream Work:** Keenan Crane, *"Spot the Cow"* (CMU 3D Model Repository, <https://www.cs.cmu.edu/~kmcrane/Projects/ModelRepository/>).
- **License:** **CC0 1.0 Universal** (Public Domain Dedication).
- **Repository Files & Modifications:**
  - [`experiments/spot_cow_and_baselines/spot_robin/assets/spot_robin_gt.obj`](experiments/spot_cow_and_baselines/spot_robin/assets/spot_robin_gt.obj) and [`experiments/spot_cow_and_baselines/baselines/track1_diffwos/assets/spot_gt.obj`](experiments/spot_cow_and_baselines/baselines/track1_diffwos/assets/spot_gt.obj) are canonically centered and scaled copies of the public-domain Spot mesh adapted to the unit simulation box.

## 3. Kuopio Tomography Challenge 2023 (KTC 2023) EIT Dataset (Suite 6: `experiments/ktc2023_eit/`)

- **Upstream Work:** M. Räsänen, P. Kuusela, J. Jauhiainen, M. Mozumder, A. Seppänen, and T. Valkonen (2024), *"Kuopio Tomography Challenge 2023 (KTC 2023)"* — real-laboratory 32-electrode saline-tank electrical impedance tomography measurements, ground-truth masks, and reference MATLAB/Python scoring utilities.
- **Upstream Record / DOI:** Zenodo Record `10986692` (<https://doi.org/10.5281/zenodo.10986692>).
- **Repository Handling:** Official Zenodo archives (`Codes_Python.zip`, `Codes_Matlab.zip`, `EvaluationData.zip`, `EvaluationData_full.zip`) are **not** committed into git; they are downloaded directly from Zenodo or linked from a local cache via `experiments/ktc2023_eit/assets/setup_assets.py` with SHA-256 verification.

## 4. NVIDIA V100 Copper Heatsink Benchmark Parameters (Suite 4: `experiments/v100_heatsink_3d/`)

- **Upstream References:**
  - Z. Wang et al. (2025), *ATSIM3.5D* (3D/3.5D thermal simulation benchmark conventions).
  - J. Liang et al. (2026), *DiffCool* (300 W NVIDIA V100 floorplan and copper heatsink inverse-design benchmark parameters).
- **Repository Handling:** All solver code, Metal kernels, FEM verification oracle, and optimization scripts in `experiments/v100_heatsink_3d/` are original MIT-licensed implementations reproducing the published physical problem parameters.

## 5. HINTS Solver Reference (Suite 3 Appendix E.1 Comparison)

- **Upstream Reference:** E. Zhang, A. Kahana, A. Kopaničáková, E. Turkel, R. Ranade, J. Pathak, and G. E. Karniadakis (2024), *"Blending neural operators and relaxation methods in PDE numerical solvers"* (HINTS, Zenodo <https://doi.org/10.5281/zenodo.13377962>).
- **Repository Handling:** `experiments/pdebench_darcy/hints.py` provides a clean-room MIT-licensed implementation of the HINTS-FCG and Red-Black SOR benchmark baselines.
