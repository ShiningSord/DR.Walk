#!/usr/bin/env python3
"""One-command generator for all 7 DR.Walk method schematic figures (Figs. 2-5)."""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/drwalk_mpl_cache")

if importlib.util.find_spec("drwalk") is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paper_schematics import (
    DEFAULT_OUT_DIR,
    make_fig2a_wost,
    make_fig2b_residual_cv,
    make_fig3_pipeline,
    make_fig3a_interface_c0,
    make_fig3b_biharmonic_lift,
    make_fig4a_frozen_load,
    make_fig4b_moving_robin,
)

GENERATORS = (
    ("Fig. 2(a)", "fig2a_wost.pdf", make_fig2a_wost.render),
    ("Fig. 2(b)", "fig2b_residual_cv.pdf", make_fig2b_residual_cv.render),
    ("Fig. 3", "fig3_pipeline.pdf", make_fig3_pipeline.render),
    ("Fig. 4(a)", "fig3a_interface_c0.pdf", make_fig3a_interface_c0.render),
    ("Fig. 4(b)", "fig3b_biharmonic_lift.pdf", make_fig3b_biharmonic_lift.render),
    ("Fig. 5(a)", "fig4a_frozen_load.pdf", make_fig4a_frozen_load.render),
    ("Fig. 5(b)", "fig4b_moving_robin.pdf", make_fig4b_moving_robin.render),
)


def render_all(out_dir: Path = DEFAULT_OUT_DIR, *, save_png: bool = False) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for label, filename, fn in GENERATORS:
        pdf_path = fn(out_dir, save_png=save_png)
        assert pdf_path.name == filename, f"Expected {filename}, got {pdf_path.name}"
        print(f"[{label:9s}] Saved {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        paths.append(pdf_path)
    return paths


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for rendered PDFs (defaults to paper_schematics/outputs/).",
    )
    parser.add_argument("--png", action="store_true", help="Also export 300 DPI PNG previews.")
    args = parser.parse_args(argv)
    render_all(args.out_dir, save_png=args.png)


if __name__ == "__main__":
    main()
