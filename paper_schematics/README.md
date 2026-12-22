# DR.Walk Paper Method Schematics (Figs. 2–5)

Self-contained vector PDF generators for all 7 analytical method schematics in **DR.Walk: Differentiable Residual Walks Beyond Surrogate Bias** ([Zixiao Wang](https://shiningsord.github.io/), [https://github.com/shiningsord/DR.Walk](https://github.com/shiningsord/DR.Walk)).

All figures share the unified typography, STIX math glyphs, TrueType Type-42 font embedding (strictly zero Type-3 fonts), and palette from `drwalk.viz_style`.

## Quick Start

```bash
# Render all 7 method schematic PDFs into paper_schematics/outputs/
python3 -m paper_schematics.render_all

# Render both PDFs and 300 DPI PNG previews into a custom directory
python3 -m paper_schematics.render_all --out-dir /tmp/drwalk_schematics --png

# Render an individual schematic
python3 -m paper_schematics.make_fig3_pipeline --out-dir paper_schematics/outputs --png
```

## Figure Inventory

| Paper Figure | Output Filename | Generator Script | Canvas (in) | Topic |
| :---: | :--- | :--- | :---: | :--- |
| **Fig. 2(a)** | `fig2a_wost.pdf` | `make_fig2a_wost.py` | `1.85 × 1.55` | Walk-on-Stars star ball $\mathrm{St}(\mathbf{x}_0)$ & silhouette point |
| **Fig. 2(b)** | `fig2b_residual_cv.pdf` | `make_fig2b_residual_cv.py` | `1.85 × 1.55` | Residual control variate on a unit ball (4× lower variance, zero bias) |
| **Fig. 3** | `fig3_pipeline.pdf` | `make_fig3_pipeline.py` | `3.25 × 1.03` | Three-stream DR.Walk primal/adjoint pipeline overview |
| **Fig. 4(a)** | `fig3a_interface_c0.pdf` | `make_fig3a_interface_c0.py` | `1.90 × 1.52` | Interface $C^0$ trace matching vs. dipole failure (Thm. 3.1) |
| **Fig. 4(b)** | `fig3b_biharmonic_lift.pdf` | `make_fig3b_biharmonic_lift.py` | `1.90 × 1.52` | Biharmonic Sobolev lift filtering grid-scale noise (Prop. 3.2) |
| **Fig. 5(a)** | `fig4a_frozen_load.pdf` | `make_fig4a_frozen_load.py` | `1.90 × 1.48` | $O(1)$ cached observation error lookup $\hat{e}_{\mathrm{obs}}(Q_j)$ |
| **Fig. 5(b)** | `fig4b_moving_robin.pdf` | `make_fig4b_moving_robin.py` | `1.90 × 1.48` | Moving Robin wall via weak shape calculus & tangential stencil |

## Verification

```bash
pytest paper_schematics/tests/test_schematics.py
```

Verifies all 7 PDFs render cleanly into an isolated temporary directory, checks non-empty file size, audits 0 Type-3 fonts via `pdffonts`, and enforces strict AST decoupling (imports only from stdlib, third-party packages, `drwalk.viz_style`, and `paper_schematics`).
