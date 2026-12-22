"""Unified publication matplotlib palette, typography, and vector-safe export helpers.

Single source of truth for figures and schematics across all DR.Walk benchmark suites.
Exposes both the architectural terracotta/cobalt palette (used in Figs. 1-14) and
standard ICML layout dimensions, context managers, and atomic vector-safe export.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from cycler import cycler
import matplotlib as mpl
import matplotlib.patheffects as pe

# ---------------------------------------------------------------------------
# 1. Architectural Method / Evaluation Palette (Hero Palette)
# ---------------------------------------------------------------------------
OUR_BLUE: str = "#1B5E9E"        # DR.Walk (Ours)
OUR_BLUE_360: str = "#3373AD"    # Secondary DR.Walk cobalt (e.g., 360 s companion)
OUR_BLUE_LIGHT: str = "#7FAAD4"  # DR.Walk companion tint
OUR_BLUE_PALE: str = "#EBF2F9"   # Soft blue highlight wash

BAD_RED: str = "#C0392B"         # Biased Pure OOD Neural / Fixed beta=1
BAD_RED_LIGHT: str = "#E6A39B"   # Secondary Pure Neural tint
BAD_RED_PALE: str = "#FBF1EF"    # Soft warm blush wash

BASE_TEAL: str = "#2A7B6F"       # Ours w/o prior (unassisted unbiased walk baseline)
BASE_TEAL_LIGHT: str = "#88BEB5" # Secondary teal tint
BASE_TEAL_PALE: str = "#EDF6F4"  # Soft sage wash

ACCENT_OCHRE: str = "#D9822B"    # Auxiliary highlight (e.g., optimal ell*, Fwd. sens. O(p))
ACCENT_OCHRE_PALE: str = "#FDF4E7"

INK: str = "#1A1A1A"             # Ground truth, target, FD, primary ink
INK_SUB: str = "#4A5058"         # Secondary charcoal
MONO_MID: str = "#7A828C"        # Muted neutral mid-gray
RULE: str = "#C8CED6"            # Hairline dividers and subtle grid guides
MONO_LIGHT: str = "#E6E9ED"      # Subtle neutral fill
MONO_WASH: str = "#F4F5F7"       # Calm architectural light-gray wash
WHITE: str = "#FFFFFF"

# High-contrast schematic palette aliases (for clean compatibility with schematic generators)
G_BLUE: str = "#4285F4"
G_RED: str = "#EA4335"
G_YELLOW: str = "#FBBC05"
G_GREEN: str = "#34A853"
G_BLACK: str = "#000000"
G_WHITE: str = WHITE

# ---------------------------------------------------------------------------
# 2. Four-Physics Boundary Palette (matches Fig. 1 and Table 1)
# ---------------------------------------------------------------------------
PHYS_SOURCE: str = "#E59A24"     # Amber       -- Volumetric Source (I)
PHYS_ROBIN: str = "#C67D5B"      # Terracotta  -- Robin Boundary (C)
PHYS_DIRICHLET: str = "#9B4D6F"  # Plum-Rose   -- Dirichlet Boundary (M)
PHYS_NEUMANN: str = "#4B83A6"    # Slate-Blue  -- Neumann Boundary (L)

PHYSICS_HEX: dict[str, str] = {
    "source": PHYS_SOURCE,
    "robin": PHYS_ROBIN,
    "dirichlet": PHYS_DIRICHLET,
    "neumann": PHYS_NEUMANN,
}
PHYSICS_COLORS: dict[str, str] = dict(PHYSICS_HEX)

METHOD_COLORS: dict[str, str] = {
    "dr_walk": OUR_BLUE,
    "drwalk": OUR_BLUE,
    "drwalk_fno": OUR_BLUE,
    "drwalk_resunet": OUR_BLUE_360,
    "drwalk_fvm": OUR_BLUE,
    "pure_neural": BAD_RED,
    "pure_fno": BAD_RED,
    "pure_resunet": BAD_RED,
    "fixed_beta1": BAD_RED,
    "no_prior": BASE_TEAL,
    "vanilla": BASE_TEAL,
    "native": BASE_TEAL,
    "raw": BASE_TEAL,
    "fwd_sens": ACCENT_OCHRE,
    "fd": INK,
    "gt": INK,
}

DOMAIN_FILL: str = "#F5F7FA"
DOMAIN_ALT: str = "#FAF5EF"
OBSTACLE_FILL: str = "#F2EBE4"
OBSTACLE_EDGE: str = "#B6A598"

DRW_CMAP: str = "inferno"
DRW_CYCLE: tuple[str, ...] = (OUR_BLUE, BAD_RED, BASE_TEAL, ACCENT_OCHRE, INK)

# Standard two-column physical widths (inches)
ICML_COL_W: float = 3.25
ICML_FULL_W: float = 6.75


def halo_effect(lw: float = 1.5, color: str = WHITE) -> list:
    """Return a clean white-halo path effect for crisp direct curve labels."""
    return [pe.withStroke(linewidth=float(lw), foreground=color)]


def build_drw_rc_params(
    *,
    schematic: bool = False,
    base_font_size: float | None = None,
    use_grid: bool = False,
) -> dict[str, object]:
    """Return publication-grade matplotlib rcParams with Type-42 TrueType vector fonts."""
    params: dict[str, object] = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "serif" if schematic else "sans-serif",
        "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "mathtext.fontset": "stix",
        "axes.edgecolor": INK,
        "axes.linewidth": 0.75,
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=list(DRW_CYCLE)),
        "axes.axisbelow": True,
        "axes.grid": bool(use_grid),
        "axes.grid.axis": "y",
        "grid.color": RULE,
        "grid.linestyle": "-",
        "grid.linewidth": 0.50,
        "grid.alpha": 0.80,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "text.color": INK,
        "figure.facecolor": WHITE,
        "figure.edgecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE,
        "savefig.transparent": False,
        "legend.frameon": False,
        "image.cmap": DRW_CMAP,
    }
    if base_font_size is not None:
        fs = float(base_font_size)
        params.update({
            "font.size": fs,
            "axes.titlesize": fs + 0.5,
            "axes.labelsize": fs,
            "xtick.labelsize": fs - 0.8,
            "ytick.labelsize": fs - 0.8,
            "legend.fontsize": fs - 0.8,
        })
    return params


def apply_drw_style(
    *,
    schematic: bool = False,
    base_font_size: float | None = None,
    use_grid: bool = False,
) -> dict[str, object]:
    """Apply clean publication typography and TrueType (Type 42) vector PDF rules."""
    params = build_drw_rc_params(
        schematic=schematic,
        base_font_size=base_font_size,
        use_grid=use_grid,
    )
    mpl.rcParams.update(params)
    return params


@contextmanager
def drw_style_context(
    *,
    schematic: bool = False,
    base_font_size: float | None = None,
    use_grid: bool = False,
) -> Iterator[dict[str, object]]:
    """Temporarily apply the DR.Walk publication style inside a ``with`` block."""
    params = build_drw_rc_params(
        schematic=schematic,
        base_font_size=base_font_size,
        use_grid=use_grid,
    )
    with mpl.rc_context(params):
        yield params


# Backwards/cross-suite compatibility aliases
build_icml_rc_params = build_drw_rc_params
apply_icml_style = apply_drw_style
icml_style_context = drw_style_context


def style_axis(
    ax,
    *,
    grid_axis: str | None = None,
    despine: bool = True,
    spine_color: str = INK,
) -> None:
    """Style open publication axes with crisp spines and optional subtle gridlines."""
    if despine:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    for side in ("left", "bottom", "top", "right"):
        if ax.spines[side].get_visible():
            ax.spines[side].set_color(spine_color)
            ax.spines[side].set_linewidth(0.75)
    ax.tick_params(colors=INK, which="both")
    ax.set_axisbelow(True)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=RULE, linestyle="-", linewidth=0.50, alpha=0.80, zorder=0)
    else:
        ax.grid(False)


def save_figure(
    fig,
    stem_path: str | Path,
    *,
    dpi: int = 300,
    bbox_inches: str | None = None,
    pad_inches: float = 0.02,
) -> tuple[Path, Path]:
    """Atomically save a matplotlib Figure as both vector PDF (Type 42) and PNG."""
    p = Path(stem_path)
    if p.suffix.lower() in (".pdf", ".png"):
        p = p.with_suffix("")
    p.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = p.with_suffix(".pdf")
    png_path = p.with_suffix(".png")

    common = {
        "facecolor": WHITE,
        "edgecolor": WHITE,
        "bbox_inches": bbox_inches,
        "pad_inches": pad_inches,
    }
    pdf_tmp = pdf_path.with_suffix(".pdf.tmp")
    png_tmp = png_path.with_suffix(".png.tmp")
    fig.savefig(pdf_tmp, format="pdf", **common)
    fig.savefig(png_tmp, format="png", dpi=int(dpi), **common)
    pdf_tmp.replace(pdf_path)
    png_tmp.replace(png_path)
    return pdf_path, png_path


save_icml_figure = save_figure


__all__ = [
    "OUR_BLUE",
    "OUR_BLUE_360",
    "OUR_BLUE_LIGHT",
    "OUR_BLUE_PALE",
    "BAD_RED",
    "BAD_RED_LIGHT",
    "BAD_RED_PALE",
    "BASE_TEAL",
    "BASE_TEAL_LIGHT",
    "BASE_TEAL_PALE",
    "ACCENT_OCHRE",
    "ACCENT_OCHRE_PALE",
    "INK",
    "INK_SUB",
    "MONO_MID",
    "RULE",
    "MONO_LIGHT",
    "MONO_WASH",
    "WHITE",
    "G_BLUE",
    "G_RED",
    "G_YELLOW",
    "G_GREEN",
    "G_BLACK",
    "G_WHITE",
    "PHYS_SOURCE",
    "PHYS_ROBIN",
    "PHYS_DIRICHLET",
    "PHYS_NEUMANN",
    "PHYSICS_HEX",
    "PHYSICS_COLORS",
    "METHOD_COLORS",
    "DOMAIN_FILL",
    "DOMAIN_ALT",
    "OBSTACLE_FILL",
    "OBSTACLE_EDGE",
    "DRW_CMAP",
    "DRW_CYCLE",
    "ICML_COL_W",
    "ICML_FULL_W",
    "halo_effect",
    "build_drw_rc_params",
    "apply_drw_style",
    "drw_style_context",
    "build_icml_rc_params",
    "apply_icml_style",
    "icml_style_context",
    "style_axis",
    "save_figure",
    "save_icml_figure",
]
