"""KTC 2023 measurements, official FEM verifier, and circular CEM formulation.

Verifies only the official KTC 2023 Zenodo 10986692 archives and optional frozen
surrogate checkpoint via SHA-256 (zero external repository dependencies).
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import os
import sys
import warnings
from dataclasses import dataclass
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import fft, linalg, ndimage, signal
from scipy.io import loadmat
from scipy.spatial import Delaunay, cKDTree

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = Path(
    os.environ.get("DRWALK_KTC2023_DIR", str(SUITE_DIR / "outputs" / "assets"))
)
RADIUS = 0.115
ELECTRODES = 32
HALF_WIDTH = np.pi / 64
SALINE_REFERENCE = 0.792919
KTC_Z = 1e-6
ZENODO_RECORD = "10986692"

SHA256 = {
    "Codes_Matlab.zip": "93a4b1926cce9673c41fca80ee47a729f0643a52652e8e705027cd41ed179fa8",
    "Codes_Python.zip": "330d76f3c7148d2840f7f207cd90d7a98eb1d972867b70188096043c9e3261a2",
    "EvaluationData.zip": "e1003c2b652280fa052a8655ec80893e480d8a377ab7e516fced125b3ebc45c0",
    "EvaluationData_full.zip": "85c47f91c0cd15889a96108b389550edafd8bba46b40fd84447e63a62534ce42",
}
SURROGATE_SHA256 = "897dcbd0ea4b4c250981aa7aaf34ba00c33cccfc0b42a452147b1cd265621b18"
PROJECTOR = np.eye(ELECTRODES) - 1 / ELECTRODES


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory(
    root: Path = DEFAULT_DATA_DIR,
    *,
    verify: bool = True,
    include_surrogate: bool = False,
) -> dict[str, str]:
    """Fingerprint and verify the official KTC 2023 Zenodo 10986692 archives."""
    root = Path(root)
    expected_map = dict(SHA256)
    if include_surrogate:
        expected_map["eit_surrogate_g16.pt"] = SURROGATE_SHA256
    hashes: dict[str, str] = {}
    for name, expected in expected_map.items():
        target = root / name
        if not target.is_file():
            raise FileNotFoundError(
                f"Missing KTC 2023 asset {target}. Run assets/setup_assets.py "
                "with --local-source <dir> or --download."
            )
        digest = _sha256_file(target)
        hashes[name] = digest
        if verify and digest != expected:
            raise ValueError(f"SHA-256 mismatch for {target}: got {digest}, expected {expected}")
    return hashes


def _resolve_subdir(root: Path, name: str) -> Path:
    """Support both direct (<root>/<name>/) and nested (<root>/<name>/<name>/) extractions."""
    base = Path(root)
    nested = base / name / name
    if nested.is_dir():
        return nested
    return base / name


def _python_dir(root: Path) -> Path:
    return _resolve_subdir(root, "Codes_Python")


def _eval_dir(root: Path) -> Path:
    return _resolve_subdir(root, "EvaluationData")


def _eval_full_dir(root: Path) -> Path:
    return _resolve_subdir(root, "EvaluationData_full")


def has_ktc_data(root: Path = DEFAULT_DATA_DIR) -> bool:
    """Return True if the extracted KTC 2023 Python and Evaluation datasets exist under root."""
    py_dir = _python_dir(root)
    ev_dir = _eval_dir(root)
    ev_full = _eval_full_dir(root)
    return (
        (py_dir / "TrainingData" / "ref.mat").is_file()
        and (py_dir / "Mesh_dense.mat").is_file()
        and (ev_dir / "evaluation_datasets" / "level1" / "data1.mat").is_file()
        and (ev_full / "GroundTruths" / "level_1" / "1_true.mat").is_file()
    )


def voltage_vector(voltages: np.ndarray) -> np.ndarray:
    """Flatten a (measurement, injection) array in official injection-major order."""
    return np.asarray(voltages).ravel(order="F")


def noninjecting_pairs(injections: np.ndarray, mpat: np.ndarray) -> np.ndarray:
    return voltage_vector((np.abs(mpat).T @ np.abs(injections)) == 0)


@dataclass(frozen=True)
class KTCTarget:
    name: str
    injections: np.ndarray
    mpat: np.ndarray
    full: np.ndarray
    reference: np.ndarray
    occluded: np.ndarray
    occluded_reference: np.ndarray
    vincl: np.ndarray
    ground_truth: np.ndarray
    photo: Path | None

    @property
    def difference(self) -> np.ndarray:
        return self.full - self.reference

    @property
    def occluded_difference(self) -> np.ndarray:
        return np.where(self.vincl, self.occluded - self.occluded_reference, np.nan)


def load_reference(root: Path = DEFAULT_DATA_DIR, level: int | None = None) -> tuple[np.ndarray, ...]:
    folder = (
        _python_dir(root) / "TrainingData"
        if level is None
        else _eval_full_dir(root) / "evaluation_datasets" / f"level{level}"
    )
    m = loadmat(folder / "ref.mat")
    return m["Injref"], m["Mpat"].astype(float), m["Uelref"].ravel()


def load_target(number: int, *, level: int | None = None, root: Path = DEFAULT_DATA_DIR) -> KTCTarget:
    """Load training data1-4 or evaluation data1-3 at a specified difficulty level."""
    root = Path(root)
    if level is None:
        if number not in range(1, 5):
            raise ValueError("Training target must be in 1-4")
        source = _python_dir(root)
        full_dir = masked_dir = source / "TrainingData"
        truth_path = source / "GroundTruths" / f"true{number}.mat"
        name = f"train_data{number}"
    else:
        if level not in range(1, 8) or number not in range(1, 4):
            raise ValueError("Evaluation level and target must be in 1-7 and 1-3")
        source = _eval_full_dir(root)
        subdir = Path("evaluation_datasets") / f"level{level}"
        full_dir = source / subdir
        masked_dir = _eval_dir(root) / subdir
        truth_path = source / "GroundTruths" / f"level_{level}" / f"{number}_true.mat"
        name = f"L{level}_d{number}"
    full = loadmat(full_dir / f"data{number}.mat")
    masked = full if masked_dir == full_dir else loadmat(masked_dir / f"data{number}.mat")
    ref = loadmat(full_dir / "ref.mat")
    masked_ref = ref if masked_dir == full_dir else loadmat(masked_dir / "ref.mat")
    if not all(
        np.array_equal(full[key], other[other_key], equal_nan=True)
        for key, other, other_key in [
            ("Mpat", masked, "Mpat"),
            ("Inj", masked, "Inj"),
            ("Mpat", ref, "Mpat"),
            ("Inj", ref, "Injref"),
            ("Mpat", masked_ref, "Mpat"),
            ("Inj", masked_ref, "Injref"),
        ]
    ):
        raise ValueError(f"Measurement patterns differ for {name}")
    truth = loadmat(truth_path)["truth"]
    if truth.shape != (256, 256):
        raise ValueError(f"Unexpected ground-truth shape for {name}")
    occluded = masked["Uel"].ravel()
    occluded_ref = masked_ref["Uelref"].ravel()
    candidate_photo = root / "extracted_photos" / "instr-001.png"
    photo = candidate_photo if (name == "train_data1" and candidate_photo.is_file()) else None
    return KTCTarget(
        name,
        full["Inj"],
        full["Mpat"].astype(float),
        full["Uel"].ravel(),
        ref["Uelref"].ravel(),
        occluded,
        occluded_ref,
        np.isfinite(occluded) & np.isfinite(occluded_ref),
        truth,
        photo,
    )


@lru_cache(maxsize=1)
def _ssim_kernel() -> tuple[np.ndarray, np.ndarray]:
    xy = np.arange(-160.0, 161.0)
    kernel = np.exp(-(xy[:, None] ** 2 + xy**2) / (2 * 80.0**2))
    return kernel, signal.fftconvolve(np.ones((256, 256)), kernel, mode="same")


def scoring_function(ground_truth: np.ndarray, reconstruction: np.ndarray) -> float:
    """Official two-class KTC SSIM, with the same edge normalization via FFT."""
    if ground_truth.shape != (256, 256):
        raise ValueError("The shape of the given ground truth is not 256 x 256!")
    if reconstruction.shape != (256, 256):
        return 0.0
    kernel, correction = _ssim_kernel()
    scores = []
    for label in (1, 2):
        a = (np.abs(ground_truth.astype(float) - label) < 0.1).astype(float)
        b = (np.abs(reconstruction.astype(float) - label) < 0.1).astype(float)
        ma, mb, mab = [
            signal.fftconvolve(field, kernel, mode="same") / correction
            for field in (a, b, a * b)
        ]
        c1, c2 = 1e-4, 9e-4
        scores.append(
            np.mean(
                (2 * ma * mb + c1)
                * (2 * (mab - ma * mb) + c2)
                / ((ma**2 + mb**2 + c1) * (ma + mb - ma**2 - mb**2 + c2))
            )
        )
    return float(np.mean(scores))


@lru_cache(maxsize=4)
def official_modules(root: Path = DEFAULT_DATA_DIR):
    """Import the organizer's unchanged meshing, forward and scoring modules."""
    directory = str(_python_dir(Path(root)).resolve())
    sys.path.insert(0, directory)
    try:
        return tuple(importlib.import_module(n) for n in ("KTCMeshing", "KTCFwd", "KTCScoring"))
    finally:
        if directory in sys.path:
            sys.path.remove(directory)


@lru_cache(maxsize=4)
def _official_forward(root: Path):
    # Compile only SolveForward from the published source. M and K use LIL
    # during insertion and CSR for the original block assembly and solve.
    _, module, _ = official_modules(Path(root))
    source = Path(module.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "EITFEM")
    forward = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "SolveForward")
    for node in forward.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in {"M", "K"} and isinstance(node.value, ast.Call):
                if isinstance(node.value.func, ast.Attribute) and node.value.func.attr == "csr_matrix":
                    node.value.func.attr = "lil_matrix"
            if name == "tS":
                index = forward.body.index(node)
                forward.body[index:index] = ast.parse("K = K.tocsr()\nM = M.tocsr()").body
                break
    loop = next(node for node in forward.body if isinstance(node, ast.For))
    sigma_line = next(
        node
        for node in loop.body
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name)
        and node.targets[0].id == "ss"
    )
    sigma_line.value = ast.parse(
        "sigma[ind[[0, 2, 4]]] if self._cell_sigma is None else self._cell_sigma[ii]"
    ).body[0].value
    namespace = vars(module).copy()
    compiled = ast.fix_missing_locations(ast.Module(body=[forward], type_ignores=[]))
    exec(compile(compiled, str(source), "exec"), namespace)
    return namespace["SolveForward"]


@dataclass(frozen=True)
class KTCMesh:
    primary: object
    quadratic: object

    @property
    def xy(self) -> np.ndarray:
        return self.quadratic.g / RADIUS


@lru_cache(maxsize=4)
def load_mesh(density: str = "dense", root: Path = DEFAULT_DATA_DIR) -> KTCMesh:
    if density not in {"dense", "sparse"}:
        raise ValueError("Mesh density must be dense or sparse")
    root = Path(root)
    meshing, _, _ = official_modules(root)
    fields = loadmat(_python_dir(root) / f"Mesh_{density}.mat")
    meshes = []
    for suffix in ("", "2"):
        h, g = fields["H" + suffix], fields["g" + suffix]
        node = fields["Node" + suffix]
        nodes = [
            meshing.NODE(x.ravel(), e.ravel())
            for x, e in zip(node["Coordinate"].ravel(), node["ElementConnection"].ravel())
        ]
        elements = []
        for topology, boundary in zip(h, fields["Element" + suffix + "E"].ravel()):
            boundary = boundary.ravel()
            electrode = [int(boundary[0]), boundary[1:]] if boundary.size else []
            elements.append(meshing.ELEMENT(topology, electrode))
        meshes.append(meshing.Mesh(h, g, fields["elfaces" + suffix].ravel().tolist(), nodes, elements))
    return KTCMesh(*meshes)


def contact_impedances(z: float | np.ndarray) -> np.ndarray:
    values = np.broadcast_to(np.asarray(z, dtype=float).squeeze(), (ELECTRODES,)).copy()
    if np.any(values <= 0) or not np.all(np.isfinite(values)):
        raise ValueError("Contact impedances must be positive and finite")
    return values


class KTCFEM:
    """Official KTCFwd.EITFEM with injection-major measurements."""

    def __init__(
        self,
        density: str = "dense",
        injections=None,
        mpat=None,
        vincl=None,
        *,
        root: Path = DEFAULT_DATA_DIR,
    ):
        self.root = Path(root)
        self.mesh = load_mesh(density, self.root)
        if injections is None or mpat is None:
            inj_ref, mpat_ref, _ = load_reference(self.root)
            injections = inj_ref if injections is None else injections
            mpat = mpat_ref if mpat is None else mpat
        injections, mpat = np.asarray(injections), np.asarray(mpat)
        mask = np.ones((mpat.shape[1], injections.shape[1]), dtype=bool)
        if vincl is not None:
            mask[:] = np.asarray(vincl, dtype=bool).reshape(mask.shape, order="F")
        _, fwd, _ = official_modules(self.root)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning, message="the matrix subclass")
            self.solver = fwd.EITFEM(self.mesh.quadratic, injections, mpat, mask)
        self.solver._cell_sigma = None
        self._forward = _official_forward(self.root)
        self._fitted_cells = None

    def solve(self, sigma: float | np.ndarray, z: float | np.ndarray = KTC_Z) -> np.ndarray:
        if self._fitted_cells is not None:
            values = np.asarray(sigma, dtype=float)
            if values.ndim == 0:
                values = np.broadcast_to(values, self._fitted_shape)
            if values.shape != self._fitted_shape or np.any(values <= 0) or not np.all(np.isfinite(values)):
                raise ValueError("Provide positive conductivity on the fitted Cartesian cells")
            element_sigma = values.ravel()[self._fitted_cells]
            self.solver._cell_sigma = np.repeat(element_sigma[:, None, None], 3, axis=1)
            sigma = 1.0
        values = np.broadcast_to(np.asarray(sigma, dtype=float).squeeze(), (len(self.mesh.xy),))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning, message="the matrix subclass")
            u = self._forward(self.solver, values.copy().reshape(-1, 1), contact_impedances(z))
        return np.asarray(u).ravel()

    def fit_grid(self, sigma: np.ndarray, *, spacing: float = 0.012, boundary_splits: int = 2) -> KTCFEM:
        """Fit internal discontinuities and refine panels on the official boundary geometry."""
        if self._fitted_cells is not None:
            raise ValueError("Fit a grid starting from an original KTC mesh")
        sigma = np.asarray(sigma, dtype=float)
        if (
            sigma.ndim != 2
            or not 2 <= len(sigma) <= 32
            or sigma.shape[1] != len(sigma)
            or not 0.001 <= spacing <= 0.05
            or boundary_splits not in range(1, 9)
        ):
            raise ValueError("Expected a square grid and spacing between .001 and .05")
        mesh, cells = _fit_mesh(self.mesh, sigma, spacing, boundary_splits, self.root)
        result = object.__new__(KTCFEM)
        result.root = self.root
        result.mesh = mesh
        _, fwd, _ = official_modules(result.root)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=PendingDeprecationWarning, message="the matrix subclass")
            result.solver = fwd.EITFEM(mesh.quadratic, self.solver.Inj, self.solver.Mpat, self.solver.mincl)
        result._forward = self._forward
        result._fitted_cells = cells
        result._fitted_shape = sigma.shape
        return result


def _fit_mesh(original: KTCMesh, sigma: np.ndarray, spacing: float, boundary_splits: int, root: Path):
    meshing, _, _ = official_modules(root)
    old = original.quadratic
    old_tri = old.H[:, ::2]
    old_points = old.g[: len(original.primary.g)] / RADIUS
    grid = len(sigma)
    h = 2 / grid
    segments = []
    for axis, a in enumerate((sigma, sigma.T)):
        for j, i in np.argwhere(a[:, 1:] != a[:, :-1]):
            edge = np.array([[(i + 1) * h - 1, j * h - 1], [(i + 1) * h - 1, (j + 1) * h - 1]])
            segments.append(edge if axis == 0 else edge[:, ::-1])
    if not segments:
        return original, _grid_cells(old_points[old_tri].mean(axis=1), grid)
    segments = np.asarray(segments)
    if np.max(np.linalg.norm(segments, axis=-1)) >= 0.98:
        raise ValueError("Fitted discontinuities must stay inside the water collar")

    def key(x):
        return tuple(np.round(x, 12))

    desired = [np.linspace(a, b, int(np.ceil(h / spacing)) + 1) for a, b in segments]
    fine = np.unique(np.round(np.concatenate(desired), 12), axis=0)
    keep = np.ones(len(old_points), dtype=bool)
    for a, b in segments:
        fraction = np.clip((old_points - a) @ (b - a) / h**2, 0, 1)
        keep &= np.linalg.norm(old_points - a - fraction[:, None] * (b - a), axis=1) > spacing * 0.27
    points = list(old_points[keep])
    ids = {key(p): j for j, p in enumerate(points)}

    def add(p):
        k = key(p)
        if k not in ids:
            ids[k] = len(points)
            points.append(p)
        return ids[k]

    constraints = {
        tuple(sorted((add(a), add(b))))
        for segment in desired
        for a, b in zip(segment[:-1], segment[1:])
    }
    original_pairs = np.sort(old_tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    pairs, first, occurrences = np.unique(original_pairs, axis=0, return_index=True, return_counts=True)
    panels = {}
    electrodes = {}
    t = np.linspace(0, 1, 2 * boundary_splits + 1)
    panel_basis = np.stack(((1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)), axis=1)
    for (a, b), k in zip(pairs[occurrences == 1], first[occurrences == 1]):
        element, side = divmod(k, 3)
        mid = old.g[old.H[element, 2 * side + 1]] / RADIUS
        refined = panel_basis @ np.stack((old_points[a], mid, old_points[b]))
        pair = (ids[key(old_points[a])], ids[key(old_points[b])])
        panels[pair] = refined
        electrode = old.Element[element].Electrode
        if electrode and set((int(a), int(b))).issubset(electrode[1]):
            electrodes[pair] = electrode[0]

    tree = cKDTree(np.asarray(points))
    for step in (spacing, 2 * spacing):
        offsets = step * np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        candidates = (fine[:, None] + offsets).reshape(-1, 2)
        for p in candidates[tree.query(candidates)[0] > spacing * 0.55]:
            add(p)
        tree = cKDTree(np.asarray(points))

    for _ in range(12):
        tri = Delaunay(np.asarray(points)).simplices
        edges = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        unique, counts = np.unique(edges, axis=0, return_counts=True)
        missing = constraints.difference(map(tuple, unique))
        if not missing:
            break
        for a, b in sorted(missing):
            m = add((points[a] + points[b]) / 2)
            constraints.remove((a, b))
            constraints.update((tuple(sorted((a, m))), tuple(sorted((b, m)))))
    else:
        raise RuntimeError("Could not recover the grid interfaces in the verification mesh")

    if set(map(tuple, unique[counts == 1])) != set(panels):
        raise RuntimeError("The fitted verifier changed the official tank boundary")

    boundary = {}
    child_electrodes = {}
    panel_nodes = {}
    for pair, panel in panels.items():
        nodes = [add(p) for p in panel[::2]]
        panel_nodes[pair] = nodes
        for j, (a, b) in enumerate(zip(nodes[:-1], nodes[1:])):
            child = tuple(sorted((a, b)))
            boundary[child] = panel[2 * j + 1]
            if pair in electrodes:
                child_electrodes[child] = electrodes[pair]
    if boundary_splits > 1:
        refined = []
        for row in tri:
            polygon = []
            panel_count = 0
            tip = None
            for a, b, c in zip(row, np.roll(row, -1), np.roll(row, -2)):
                polygon.append(a)
                pair = tuple(sorted((a, b)))
                if pair in panel_nodes:
                    nodes = panel_nodes[pair]
                    polygon.extend(nodes[1:-1] if a < b else nodes[-2:0:-1])
                    panel_count += 1
                    tip = c
            if panel_count:
                if panel_count > 1:
                    tip = add(np.mean([points[j] for j in row], axis=0))
                refined.extend(
                    (tip, a, b) for a, b in zip(polygon, np.roll(polygon, -1)) if tip not in (a, b)
                )
            else:
                refined.append(row)
        tri = np.asarray(refined, dtype=np.int32)
        edges = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        unique = np.unique(edges, axis=0)

    starts = len(points)
    midpoints = {}
    for a, b in unique:
        pair = (a, b)
        midpoints[pair] = len(points)
        points.append(boundary.get(pair, (points[a] + points[b]) / 2))
    connectivity = np.empty((len(tri), 6), dtype=np.int32)
    connectivity[:, ::2] = tri
    elements = []
    faces = [set() for _ in range(ELECTRODES)]
    for j, corners in enumerate(tri):
        electrode = []
        for k in range(3):
            a, b = corners[k], corners[(k + 1) % 3]
            pair = tuple(sorted((a, b)))
            m = midpoints[pair]
            connectivity[j, 2 * k + 1] = m
            if pair in child_electrodes:
                ell = child_electrodes[pair]
                inds = np.array([a, m, b])
                electrode = [ell, inds]
                faces[ell].update(inds)
        elements.append(meshing.ELEMENT(connectivity[j], electrode))
    coordinates = np.asarray(points) * RADIUS
    volume = meshing.Mesh(connectivity, coordinates, faces, [None] * len(points), elements)
    return KTCMesh(original.primary, volume), _grid_cells(np.asarray(points[:starts])[tri].mean(axis=1), grid)


def _grid_cells(xy: np.ndarray, grid: int) -> np.ndarray:
    indices = np.clip(np.floor((xy + 1) * (grid / 2)).astype(int), 0, grid - 1)
    return indices[:, 1] * grid + indices[:, 0]


@lru_cache(maxsize=1)
def _electrode_quadrature() -> tuple[np.ndarray, np.ndarray]:
    t, w = leggauss(256)
    return t * HALF_WIDTH, w * HALF_WIDTH


class DiskCEM:
    """Fourier Galerkin on the exact unit circle with physical contact impedances."""

    def __init__(self, sigma: float = SALINE_REFERENCE, z: float | np.ndarray = KTC_Z, aliases: int = 120):
        if not np.isfinite(sigma) or sigma <= 0 or aliases < 1:
            raise ValueError("Positive conductivity and at least one harmonic alias are required")
        self.sigma = float(sigma)
        self.z = contact_impedances(z)
        self.aliases = aliases
        self.mu = RADIUS / (self.sigma * self.z)
        extent = ELECTRODES * aliases + ELECTRODES // 2
        self.modes = np.arange(-extent, extent + 1)
        samples = np.arange(ELECTRODES)
        self.phases = np.exp(-2j * np.pi / ELECTRODES * samples[:, None] * samples)
        self.trace = self._trace()
        if np.all(self.z == self.z[0]):
            lam = self._uniform_eigenvalues()
            self.Y0 = ground((self.phases.conj().T * lam) @ self.phases / ELECTRODES).real
        else:
            self.Y0 = self._energy()

    def _trace(self) -> np.ndarray:
        n = self.modes
        residues = n % ELECTRODES
        source_shape = HALF_WIDTH / np.pi * np.sinc(n * HALF_WIDTH / np.pi)
        groups = [np.flatnonzero(residues == q) for q in range(ELECTRODES)]
        average = np.exp(np.mean(np.log(self.mu)))
        contact = np.sinc(np.arange(len(n)) * HALF_WIDTH / np.pi) / 2
        uniform = np.all(self.mu == self.mu[0])
        if uniform:
            coefficients = np.zeros(len(n))
            coefficients[n == 0] = 1
            for q in range(1, ELECTRODES // 2 + 1):
                g = groups[q]
                matrix = linalg.toeplitz(contact[(n[g] - n[g][0])])
                matrix.flat[:: len(g) + 1] += np.abs(n[g]) / self.mu[0]
                coefficients[g] = linalg.solve(matrix, ELECTRODES * source_shape[g], assume_a="pos")
                coefficients[len(n) - 1 - g] = coefficients[g].copy()
            self._uniform_coefficients = coefficients
            return coefficients[:, None] * self.phases[residues] / ELECTRODES

        factors = []
        for g in groups:
            matrix = linalg.toeplitz(contact[(n[g] - n[g][0])])
            matrix.flat[:: len(g) + 1] += np.abs(n[g]) / average
            factors.append(linalg.cho_factor(matrix, check_finite=False))
        sequence = self.phases @ self.mu
        difference = np.arange(len(n))
        column = HALF_WIDTH / np.pi * np.sinc(difference * HALF_WIDTH / np.pi)
        column = column * sequence[difference % ELECTRODES]
        embedding = np.r_[
            column,
            np.zeros(fft.next_fast_len(2 * len(n) - 1) - (2 * len(n) - 1)),
            column[:0:-1].conj(),
        ]
        spectrum = fft.fft(embedding)[:, None]
        rhs = source_shape[:, None] * self.phases[residues] * self.mu
        x = np.zeros_like(rhs)
        r = rhs.copy()
        direction = np.zeros_like(x)
        last = np.ones(ELECTRODES)
        for iteration in range(200):
            preconditioned = np.empty_like(r)
            for g, factor in zip(groups, factors):
                preconditioned[g] = linalg.cho_solve(factor, r[g], check_finite=False) / average
            inner = np.einsum("nm,nm->m", r.conj(), preconditioned).real
            direction = preconditioned + direction * (inner / last)
            product = np.abs(n[:, None]) * direction + fft.ifft(
                spectrum * fft.fft(direction, n=len(spectrum), axis=0), axis=0
            )[: len(n)]
            step = inner / np.einsum("nm,nm->m", direction.conj(), product).real
            x += step * direction
            r -= step * product
            if np.max(np.linalg.norm(r, axis=0) / np.linalg.norm(rhs, axis=0)) < 2e-12:
                return (x + x[::-1].conj()) / 2
            last = inner
        raise RuntimeError(f"Nonuniform-contact Fourier solve failed after {iteration + 1} iterations")

    def _uniform_eigenvalues(self) -> np.ndarray:
        n, c = self.modes, self._uniform_coefficients
        q = n % ELECTRODES
        t, w = _electrode_quadrature()
        lam = np.zeros(ELECTRODES)
        exponential = np.exp(32j * t[:, None] * np.arange(-self.aliases - 1, self.aliases + 2))
        for mode in range(1, ELECTRODES // 2 + 1):
            mask = q == mode
            coefficients = c[mask]
            values = np.exp(1j * mode * t) * (
                exponential[:, (n[mask] - mode) // 32 + self.aliases + 1] @ coefficients
            )
            bulk = (2 * np.pi / ELECTRODES) * np.dot(np.abs(n[mask]), coefficients**2)
            robin = self.mu[0] * np.dot(w, np.abs(1 - values) ** 2)
            lam[mode] = lam[-mode] = self.sigma * (bulk + robin)
        return lam

    def _energy(self) -> np.ndarray:
        t, w = _electrode_quadrature()
        n = self.modes
        result = self.bulk_gram.copy()
        phase = np.exp(1j * t[:, None] * n)
        for ell in range(ELECTRODES):
            values = phase @ (self.trace * self.phases[n % ELECTRODES, ell, None].conj())
            values[:, ell] -= 1
            result += self.mu[ell] * (values.conj().T @ (values * w[:, None])).real
        return ground(self.sigma * result)

    @cached_property
    def bulk_gram(self) -> np.ndarray:
        """Integral of the 32 homogeneous lead-field gradient products."""
        return ground(2 * np.pi * (self.trace.conj().T @ (np.abs(self.modes[:, None]) * self.trace)).real)

    def _evaluate(self, xy: np.ndarray, gradient: bool) -> np.ndarray:
        xy = np.asarray(xy, dtype=float)
        if xy.ndim < 1 or xy.shape[-1] != 2:
            raise ValueError("Expected [..., 2] unit-disk points")
        shape = xy.shape[:-1]
        x, y = xy.reshape(-1, 2).T
        p = y - 1j * x
        if np.any(np.abs(p) > 1 + 1e-12) or not np.all(np.isfinite(p)):
            raise ValueError("Fourier fields are defined on the closed unit disk")
        channels = (2, ELECTRODES) if gradient else (ELECTRODES,)
        output = np.empty((len(p), *channels))
        positive = self.trace[len(self.modes) // 2 :]
        remaining = np.arange(len(p))
        for bound in (0.75, 0.9, 0.96, 0.985, 1.000000000001):
            inside = np.abs(p[remaining]) <= bound
            ids, remaining = remaining[inside], remaining[~inside]
            if not len(ids):
                continue
            limit = (
                len(positive) - 1
                if bound >= 1
                else min(len(positive) - 1, int(np.ceil(np.log(1e-17) / np.log(bound))))
            )
            exponent = np.arange(limit)
            coefficients = positive[1 : limit + 1]
            for start in range(0, len(ids), 1024):
                i = ids[start : start + 1024]
                powers = p[i, None] ** exponent
                if gradient:
                    v = powers @ ((exponent + 1)[:, None] * coefficients)
                    output[i, 0] = 2 * v.imag
                    output[i, 1] = 2 * v.real
                else:
                    output[i] = positive[0].real + 2 * (p[i, None] * (powers @ coefficients)).real
        return output.reshape(*shape, *channels)

    def psi0(self, xy: np.ndarray) -> np.ndarray:
        return self._evaluate(xy, False)

    def grad_psi0(self, xy: np.ndarray) -> np.ndarray:
        return self._evaluate(xy, True)

    def measure(self, injections: np.ndarray, mpat: np.ndarray) -> np.ndarray:
        return voltage_vector(mpat.T @ solve_grounded(self.Y0, injections))

    @lru_cache(maxsize=3)
    def gradient_lookup(self, size: int = 321) -> GradientLookup:
        if size < 101:
            raise ValueError("A disk gradient lookup needs at least 101 points per axis")
        grid = np.linspace(-1, 1, size)
        x, y = np.meshgrid(grid, grid)
        points = np.stack((x, y), axis=-1)
        valid = np.linalg.norm(points, axis=-1) <= min(1.0, 0.94 + 9.0 / (size - 1))
        values = np.zeros((size, size, 2, ELECTRODES), dtype=np.float32)
        values[valid] = self.grad_psi0(points[valid])
        return GradientLookup(values)


def ground(y: np.ndarray) -> np.ndarray:
    return PROJECTOR @ ((y + y.swapaxes(-1, -2)) / 2) @ PROJECTOR


def solve_grounded(y: np.ndarray, currents: np.ndarray) -> np.ndarray:
    return linalg.solve(y + 1 / ELECTRODES, PROJECTOR @ currents, assume_a="pos")


def _lookup_weights(t: np.ndarray) -> np.ndarray:
    nodes = np.arange(-2, 4)
    return np.stack(
        [
            np.prod((t[..., None] - nodes[nodes != j]) / (j - nodes[nodes != j]), axis=-1)
            for j in nodes
        ],
        axis=-1,
    )


@dataclass(frozen=True)
class GradientLookup:
    values: np.ndarray

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy)
        if np.any(np.linalg.norm(xy, axis=-1) > 0.94):
            raise ValueError("Lookup stencils are validated for r <= .94")
        scaled = (xy + 1) * ((len(self.values) - 1) / 2)
        ij = np.floor(scaled).astype(int)
        weights = _lookup_weights(scaled - ij)
        ids = ij[..., None] + np.arange(-2, 4)
        ids = np.clip(ids, 0, len(self.values) - 1)
        field = self.values[ids[..., 1, :, None], ids[..., 0, None, :]]
        return np.einsum("...i,...j,...ijcm->...cm", weights[..., 1, :], weights[..., 0, :], field)


def calibrate_saline(root: Path = DEFAULT_DATA_DIR, *, z: float = KTC_Z, density: str = "sparse") -> float:
    """Fit inverse conductivity to the reference with a unit-saline FEM solve."""
    injections, mpat, reference = load_reference(root)
    fem = KTCFEM(density, injections, mpat, root=root)
    voltage = fem.solve(1.0, z)
    return float(np.dot(voltage, voltage) / np.dot(reference, voltage))


@dataclass(frozen=True)
class SalineDrift:
    name: str
    raw_corr: float
    drift_corr: float
    drift_fraction: float
    saline: float
    inclusion_scale: float


def diagnose_saline_drift(
    number: int = 4,
    *,
    level: int | None = None,
    root: Path = DEFAULT_DATA_DIR,
    sigma: float = SALINE_REFERENCE,
    z: float = KTC_Z,
) -> SalineDrift:
    """Regress measured differences on simulated inclusion and water-tank modes."""
    target = load_target(number, level=level, root=root)
    fem = KTCFEM("dense", target.injections, target.mpat, root=root)
    x, y = fem.mesh.xy.T
    pixels = np.stack(((1 - y) * 128 - 0.5, (x + 1) * 128 - 0.5))
    labels = ndimage.map_coordinates(target.ground_truth, pixels, order=0, mode="constant")
    background = fem.solve(sigma, z)
    phantom = fem.solve(sigma * np.take([1.0, 0.05, 4.0], labels), z)
    inclusion = phantom - background
    observed = target.difference
    weights, *_ = linalg.lstsq(np.column_stack((inclusion, background)), observed)
    corrected = observed - weights[1] * target.reference
    drift = 1 / (1 + weights[1]) - 1
    return SalineDrift(
        target.name,
        float(np.corrcoef(observed, inclusion)[0, 1]),
        float(np.corrcoef(corrected, inclusion)[0, 1]),
        float(drift),
        float(sigma * (1 + drift)),
        float(weights[0]),
    )
