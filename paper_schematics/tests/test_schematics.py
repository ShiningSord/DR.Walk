"""Verification suite for all 7 DR.Walk method schematic generators (Figs. 2-5).

Verifies:
  1. All 7 PDFs render cleanly into an isolated temporary directory via render_all
  2. Every generated PDF is non-empty and valid PDF header
  3. Zero Type-3 fonts (verified via pdffonts when installed, plus PDF stream check)
  4. Strict AST decoupling (zero cross-experiment imports, zero legacy drw_palette/drw_style imports)
"""

from __future__ import annotations

import ast
import shutil
import subprocess
from pathlib import Path

from paper_schematics import SCHEMATICS_DIR
from paper_schematics.render_all import GENERATORS, render_all

EXPECTED_PDFS = (
    "fig2a_wost.pdf",
    "fig2b_residual_cv.pdf",
    "fig3_pipeline.pdf",
    "fig3a_interface_c0.pdf",
    "fig3b_biharmonic_lift.pdf",
    "fig4a_frozen_load.pdf",
    "fig4b_moving_robin.pdf",
)


def test_render_all_seven_schematics_and_zero_type3_fonts(tmp_path: Path) -> None:
    assert len(GENERATORS) == 7
    pdfs = render_all(tmp_path, save_png=False)
    assert tuple(p.name for p in pdfs) == EXPECTED_PDFS

    pdffonts = shutil.which("pdffonts")
    for pdf_path in pdfs:
        assert pdf_path.is_file()
        size = pdf_path.stat().st_size
        assert size > 2_000, f"{pdf_path.name} is unexpectedly small ({size} bytes)"
        header = pdf_path.read_bytes()[:8]
        assert header.startswith(b"%PDF-"), f"{pdf_path.name} missing PDF header"
        raw_bytes = pdf_path.read_bytes()
        assert b"/Subtype /Type3" not in raw_bytes, f"Type-3 font object found in {pdf_path.name}"
        if pdffonts is not None:
            font_table = subprocess.check_output([pdffonts, str(pdf_path)], text=True)
            assert "Type 3" not in font_table, f"pdffonts reported Type-3 font in {pdf_path.name}:\n{font_table}"


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module)
    return mods


def test_strict_ast_decoupling() -> None:
    forbidden_prefixes = ("experiments", "diff_reswost_bench", "drw_palette", "drw_style")
    for py in SCHEMATICS_DIR.rglob("*.py"):
        for mod in _imported_modules(py):
            for bad in forbidden_prefixes:
                assert not mod.startswith(bad), f"Illegal import {mod} in {py}"
