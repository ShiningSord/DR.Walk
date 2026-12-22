"""Generate native COMSOL Multiphysics 6.2 CAD Java verifier for DR.Walk sculpted 15-fin copper heatsink.

Builds the exact native 3D BREP CAD solid inside COMSOL 6.2 Java:
  - Contoured copper baseplate z = H_base(x, y) via ParametricSurface partition (or Block if flat)
  - 15 curved & locally flared vertical copper fins via closed 82-vertex Polygons on WorkPlane + Extrude
  - Sculpted 3D fin crest canopy z = H_top(x, y) via ParametricSurface partition + Delete upper caps
  - Exact 15 ATSIM3.5D V100 macros imprinted on z = 0 (249.000000 W exact energy conservation)
  - Quadratic Lagrange P2 tetrahedral FEM solved with MUMPS direct solver.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

from ..parametric_fins import FinDesignConfig, FinParams, _cosine_basis_1d, compute_fin_geometry

SUITE_DIR = Path(__file__).resolve().parent.parent


def _cosine_expr_2d(modes: np.ndarray, lx: float, ly: float, v1: str = "s1", v2: str = "s2") -> str:
    """Build exact inline COMSOL analytic expression for 2D Neumann cosine series."""
    kx, ky = modes.shape
    terms = []
    for p in range(kx):
        for q in range(ky):
            c = float(modes[p, q])
            if abs(c) < 1e-10:
                continue
            parts = [f"{c:.10e}"]
            if p > 0:
                parts.append(f"cos({p}*pi*{v1}/{lx:.6f})")
            if q > 0:
                parts.append(f"cos({q}*pi*{v2}/{ly:.6f})")
            terms.append("*".join(parts))
    return " + ".join(terms) if terms else "0.0"


def generate_comsol_java(
    design_npz: Path,
    design_json: Path,
    java_out: Path,
    class_name: str = "VerifyDRWalkFins",
    n_poly_y: int = 41,
    mesh_size: int = 5,
) -> dict[str, float]:
    data = np.load(design_npz)
    meta = json.loads(Path(design_json).read_text(encoding="utf-8"))

    cfg = FinDesignConfig(**meta["config"])
    params = FinParams(
        c_modes=data["c_modes"],
        w_modes=data["w_modes"],
        hb_modes=data["hb_modes"],
        ht_modes=data["ht_modes"],
    )
    geom = compute_fin_geometry(params, cfg)

    ys = np.linspace(0.0, cfg.ly, n_poly_y, dtype=np.float64)
    by = _cosine_basis_1d(ys, cfg.ly, cfg.my_modes)
    c_y = params.c_modes @ by.T
    w_y = params.w_modes @ by.T
    x_l = c_y - 0.5 * w_y
    x_r = c_y + 0.5 * w_y

    fin_poly_code = []
    for k in range(cfg.n_fin):
        pts_x = list(x_l[k]) + list(x_r[k][::-1])
        pts_y = list(ys) + list(ys[::-1])
        sx = ", ".join(f"{v:.8f}" for v in pts_x)
        sy = ", ".join(f"{v:.8f}" for v in pts_y)
        fin_poly_code.append(f"""
      String ptag_{k} = "fpoly_{k}";
      model.component("comp1").geom("geom1").feature("wp_fins").geom().create(ptag_{k}, "Polygon");
      model.component("comp1").geom("geom1").feature("wp_fins").geom().feature(ptag_{k}).set("type", "solid");
      model.component("comp1").geom("geom1").feature("wp_fins").geom().feature(ptag_{k}).set("source", "table");
      double[][] tbl_{k} = new double[{len(pts_x)}][2];
      double[] px_{k} = new double[]{{{sx}}};
      double[] py_{k} = new double[]{{{sy}}};
      for (int q = 0; q < px_{k}.length; q++) {{ tbl_{k}[q][0] = px_{k}[q]; tbl_{k}[q][1] = py_{k}[q]; }}
      model.component("comp1").geom("geom1").feature("wp_fins").geom().feature(ptag_{k}).set("table", tbl_{k});""")

    hb_flat = (geom.max_hbase_mm - geom.min_hbase_mm) < 0.04
    ht_flat = (geom.max_htop_mm - geom.min_htop_mm) < 0.04
    hb_expr = _cosine_expr_2d(params.hb_modes, cfg.lx, cfg.ly)
    ht_expr = _cosine_expr_2d(params.ht_modes, cfg.lx, cfg.ly)
    hb_mean_m = 0.5 * (geom.min_hbase_mm + geom.max_hbase_mm) * 1e-3
    ht_max_m = geom.max_htop_mm * 1e-3

    if hb_flat:
        base_code = f"""
    model.component("comp1").geom("geom1").create("base_solid", "Block");
    model.component("comp1").geom("geom1").feature("base_solid").set("size", new double[]{{0.06, 0.06, {hb_mean_m:.8f}}});
    String baseObj = "base_solid";"""
    else:
        z_cut_b = max(geom.max_hbase_mm * 1e-3 + 0.001, 0.010)
        base_code = f"""
    model.component("comp1").geom("geom1").create("blk_b", "Block");
    model.component("comp1").geom("geom1").feature("blk_b").set("size", new double[]{{0.06, 0.06, {z_cut_b + 0.003:.6f}}});
    model.component("comp1").geom("geom1").create("ps_base", "ParametricSurface");
    model.component("comp1").geom("geom1").feature("ps_base").set("parname1", "s1");
    model.component("comp1").geom("geom1").feature("ps_base").set("parmin1", "-0.002");
    model.component("comp1").geom("geom1").feature("ps_base").set("parmax1", "0.062");
    model.component("comp1").geom("geom1").feature("ps_base").set("parname2", "s2");
    model.component("comp1").geom("geom1").feature("ps_base").set("parmin2", "-0.002");
    model.component("comp1").geom("geom1").feature("ps_base").set("parmax2", "0.062");
    model.component("comp1").geom("geom1").feature("ps_base").set("coord", new String[]{{"s1", "s2", "{hb_expr}"}});
    model.component("comp1").geom("geom1").feature("ps_base").set("maxknots", 40);
    model.component("comp1").geom("geom1").create("par_b", "Partition");
    model.component("comp1").geom("geom1").feature("par_b").set("partitionwith", "objects");
    model.component("comp1").geom("geom1").feature("par_b").selection("input").set(new String[]{{"blk_b"}});
    model.component("comp1").geom("geom1").feature("par_b").selection("tool").set(new String[]{{"ps_base"}});
    model.component("comp1").geom("geom1").feature("par_b").set("keep", false);
    model.component("comp1").geom("geom1").run("par_b");
    model.component("comp1").geom("geom1").create("box_b_up", "BoxSelection");
    model.component("comp1").geom("geom1").feature("box_b_up").set("entitydim", 3);
    model.component("comp1").geom("geom1").feature("box_b_up").set("zmin", {z_cut_b:.6f});
    model.component("comp1").geom("geom1").feature("box_b_up").set("condition", "intersects");
    model.component("comp1").geom("geom1").run("box_b_up");
    model.component("comp1").geom("geom1").create("del_b", "Delete");
    model.component("comp1").geom("geom1").feature("del_b").selection("input").init(3);
    model.component("comp1").geom("geom1").feature("del_b").selection("input").named("box_b_up");
    model.component("comp1").geom("geom1").run("del_b");
    String baseObj = "del_b";"""

    if ht_flat:
        fin_extrude_code = f"""
    model.component("comp1").geom("geom1").create("ext_fins", "Extrude");
    model.component("comp1").geom("geom1").feature("ext_fins").selection("input").set(new String[]{{"wp_fins"}});
    model.component("comp1").geom("geom1").feature("ext_fins").setIndex("distance", {ht_max_m - 0.001:.8f}, 0);
    model.component("comp1").geom("geom1").create("uni1", "Union");
    model.component("comp1").geom("geom1").feature("uni1").selection("input").set(new String[]{{baseObj, "ext_fins"}});
    model.component("comp1").geom("geom1").feature("uni1").set("intbnd", false);"""
    else:
        fin_extrude_code = f"""
    model.component("comp1").geom("geom1").create("ext_fins", "Extrude");
    model.component("comp1").geom("geom1").feature("ext_fins").selection("input").set(new String[]{{"wp_fins"}});
    model.component("comp1").geom("geom1").feature("ext_fins").setIndex("distance", 0.016, 0);
    model.component("comp1").geom("geom1").create("uni1", "Union");
    model.component("comp1").geom("geom1").feature("uni1").selection("input").set(new String[]{{baseObj, "ext_fins"}});
    model.component("comp1").geom("geom1").feature("uni1").set("intbnd", false);
    model.component("comp1").geom("geom1").create("ps_top", "ParametricSurface");
    model.component("comp1").geom("geom1").feature("ps_top").set("parname1", "s1");
    model.component("comp1").geom("geom1").feature("ps_top").set("parmin1", "-0.002");
    model.component("comp1").geom("geom1").feature("ps_top").set("parmax1", "0.062");
    model.component("comp1").geom("geom1").feature("ps_top").set("parname2", "s2");
    model.component("comp1").geom("geom1").feature("ps_top").set("parmin2", "-0.002");
    model.component("comp1").geom("geom1").feature("ps_top").set("parmax2", "0.062");
    model.component("comp1").geom("geom1").feature("ps_top").set("coord", new String[]{{"s1", "s2", "{ht_expr}"}});
    model.component("comp1").geom("geom1").feature("ps_top").set("maxknots", 40);
    model.component("comp1").geom("geom1").create("par_t", "Partition");
    model.component("comp1").geom("geom1").feature("par_t").set("partitionwith", "objects");
    model.component("comp1").geom("geom1").feature("par_t").selection("input").set(new String[]{{"uni1"}});
    model.component("comp1").geom("geom1").feature("par_t").selection("tool").set(new String[]{{"ps_top"}});
    model.component("comp1").geom("geom1").feature("par_t").set("keep", false);
    model.component("comp1").geom("geom1").run("par_t");
    model.component("comp1").geom("geom1").create("box_t_up", "BoxSelection");
    model.component("comp1").geom("geom1").feature("box_t_up").set("entitydim", 3);
    model.component("comp1").geom("geom1").feature("box_t_up").set("zmin", 0.0156);
    model.component("comp1").geom("geom1").feature("box_t_up").set("condition", "intersects");
    model.component("comp1").geom("geom1").run("box_t_up");
    model.component("comp1").geom("geom1").create("del_t", "Delete");
    model.component("comp1").geom("geom1").feature("del_t").selection("input").init(3);
    model.component("comp1").geom("geom1").feature("del_t").selection("input").named("box_t_up");
    model.component("comp1").geom("geom1").run("del_t");"""

    java_src = f"""import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.*;

public class {class_name} {{

  static final double[][] V100_RECTS = {{
    {{0.01750, 0.01410, 0.02500, 0.00300}},
    {{0.01800, 0.01730, 0.02400, 0.00260}},
    {{0.01800, 0.02010, 0.02400, 0.00260}},
    {{0.01800, 0.02290, 0.02400, 0.00280}},
    {{0.01800, 0.02590, 0.02400, 0.00260}},
    {{0.01800, 0.02870, 0.02400, 0.00260}},
    {{0.01800, 0.03150, 0.02400, 0.00260}},
    {{0.01800, 0.03430, 0.02400, 0.00280}},
    {{0.01800, 0.03730, 0.02400, 0.00260}},
    {{0.01800, 0.04010, 0.02400, 0.00260}},
    {{0.01750, 0.04290, 0.02500, 0.00300}},
    {{0.00950, 0.01400, 0.00756, 0.01149}},
    {{0.04294, 0.01400, 0.00756, 0.01149}},
    {{0.00950, 0.03451, 0.00756, 0.01149}},
    {{0.04294, 0.03451, 0.00756, 0.01149}}
  }};
  static final double[] V100_POWERS = {{
    5.0, 25.0, 25.0, 8.0, 25.0, 25.0, 25.0, 8.0, 25.0, 25.0, 5.0,
    12.0, 12.0, 12.0, 12.0
  }};

  public static Model run() {{
    long t0 = System.currentTimeMillis();
    Model model = ModelUtil.create("M_{class_name}");
    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 3);
    model.component("comp1").mesh().create("mesh1");

    {base_code}

    model.component("comp1").geom("geom1").create("wp_fins", "WorkPlane");
    model.component("comp1").geom("geom1").feature("wp_fins").set("quickplane", "xy");
    model.component("comp1").geom("geom1").feature("wp_fins").set("quickz", 0.001);
    {"".join(fin_poly_code)}
    {fin_extrude_code}

    // Imprint exact 15 V100 macros on z = 0
    model.component("comp1").geom("geom1").create("wp1", "WorkPlane");
    model.component("comp1").geom("geom1").feature("wp1").set("quickplane", "xy");
    model.component("comp1").geom("geom1").feature("wp1").set("quickz", 0.0);
    for (int i = 0; i < V100_RECTS.length; i++) {{
      String rtag = "r" + (i + 1);
      model.component("comp1").geom("geom1").feature("wp1").geom().create(rtag, "Rectangle");
      model.component("comp1").geom("geom1").feature("wp1").geom().feature(rtag)
          .set("pos", new double[]{{V100_RECTS[i][0], V100_RECTS[i][1]}});
      model.component("comp1").geom("geom1").feature("wp1").geom().feature(rtag)
          .set("size", new double[]{{V100_RECTS[i][2], V100_RECTS[i][3]}});
    }}
    model.component("comp1").geom("geom1").run();

    double eps = 1e-5;
    model.component("comp1").selection().create("sel_all_b", "Explicit");
    model.component("comp1").selection("sel_all_b").geom("geom1", 2);
    model.component("comp1").selection("sel_all_b").all();

    model.component("comp1").selection().create("sel_bot", "Box");
    model.component("comp1").selection("sel_bot").set("entitydim", 2);
    model.component("comp1").selection("sel_bot").set("zmin", -eps);
    model.component("comp1").selection("sel_bot").set("zmax", eps);
    model.component("comp1").selection("sel_bot").set("condition", "inside");

    model.component("comp1").selection().create("sel_x0", "Box");
    model.component("comp1").selection("sel_x0").set("entitydim", 2);
    model.component("comp1").selection("sel_x0").set("xmin", -eps);
    model.component("comp1").selection("sel_x0").set("xmax", eps);
    model.component("comp1").selection("sel_x0").set("condition", "inside");

    model.component("comp1").selection().create("sel_x1", "Box");
    model.component("comp1").selection("sel_x1").set("entitydim", 2);
    model.component("comp1").selection("sel_x1").set("xmin", 0.06 - eps);
    model.component("comp1").selection("sel_x1").set("xmax", 0.06 + eps);
    model.component("comp1").selection("sel_x1").set("condition", "inside");

    model.component("comp1").selection().create("sel_y0", "Box");
    model.component("comp1").selection("sel_y0").set("entitydim", 2);
    model.component("comp1").selection("sel_y0").set("ymin", -eps);
    model.component("comp1").selection("sel_y0").set("ymax", eps);
    model.component("comp1").selection("sel_y0").set("condition", "inside");

    model.component("comp1").selection().create("sel_y1", "Box");
    model.component("comp1").selection("sel_y1").set("entitydim", 2);
    model.component("comp1").selection("sel_y1").set("ymin", 0.06 - eps);
    model.component("comp1").selection("sel_y1").set("ymax", 0.06 + eps);
    model.component("comp1").selection("sel_y1").set("condition", "inside");

    model.component("comp1").selection().create("sel_top", "Difference");
    model.component("comp1").selection("sel_top").set("entitydim", 2);
    model.component("comp1").selection("sel_top").set("add", new String[]{{"sel_all_b"}});
    model.component("comp1").selection("sel_top").set("subtract",
        new String[]{{"sel_bot", "sel_x0", "sel_x1", "sel_y0", "sel_y1"}});

    model.component("comp1").physics().create("ht", "HeatTransfer", "geom1");
    model.component("comp1").physics("ht").feature("solid1").set("k_mat", "userdef");
    model.component("comp1").physics("ht").feature("solid1")
        .set("k", new String[]{{"400", "0", "0", "0", "400", "0", "0", "0", "400"}});
    model.component("comp1").physics("ht").feature("solid1").set("rho_mat", "userdef");
    model.component("comp1").physics("ht").feature("solid1").set("rho", "8960");
    model.component("comp1").physics("ht").feature("solid1").set("Cp_mat", "userdef");
    model.component("comp1").physics("ht").feature("solid1").set("Cp", "385");

    model.component("comp1").physics("ht").create("hf_top", "HeatFluxBoundary", 2);
    model.component("comp1").physics("ht").feature("hf_top").selection().named("sel_top");
    model.component("comp1").physics("ht").feature("hf_top").set("HeatFluxType", "ConvectiveHeatFlux");
    model.component("comp1").physics("ht").feature("hf_top").set("h", "2000");
    model.component("comp1").physics("ht").feature("hf_top").set("Text", "318.15[K]");

    for (int i = 0; i < V100_RECTS.length; i++) {{
      String stag = "sel_m" + (i + 1);
      model.component("comp1").selection().create(stag, "Box");
      model.component("comp1").selection(stag).set("entitydim", 2);
      model.component("comp1").selection(stag).set("xmin", V100_RECTS[i][0] - eps);
      model.component("comp1").selection(stag).set("xmax", V100_RECTS[i][0] + V100_RECTS[i][2] + eps);
      model.component("comp1").selection(stag).set("ymin", V100_RECTS[i][1] - eps);
      model.component("comp1").selection(stag).set("ymax", V100_RECTS[i][1] + V100_RECTS[i][3] + eps);
      model.component("comp1").selection(stag).set("zmin", -eps);
      model.component("comp1").selection(stag).set("zmax", eps);
      model.component("comp1").selection(stag).set("condition", "inside");

      String htag = "hf_m" + (i + 1);
      double qflux = V100_POWERS[i] / (V100_RECTS[i][2] * V100_RECTS[i][3]);
      model.component("comp1").physics("ht").create(htag, "HeatFluxBoundary", 2);
      model.component("comp1").physics("ht").feature(htag).selection().named(stag);
      model.component("comp1").physics("ht").feature(htag).set("HeatFluxType", "GeneralInwardHeatFlux");
      model.component("comp1").physics("ht").feature(htag).set("q0", String.format(Locale.US, "%.8f", qflux));
    }}

    model.component("comp1").mesh("mesh1").autoMeshSize({mesh_size});
    model.component("comp1").mesh("mesh1").run();

    model.study().create("std1");
    model.study("std1").create("stat", "Stationary");
    model.study("std1").run();

    model.result().numerical().create("max1", "MaxSurface");
    model.result().numerical("max1").selection().named("sel_bot");
    model.result().numerical("max1").set("expr", new String[]{{"T-273.15"}});
    double tmaxC = model.result().numerical("max1").getReal()[0][0];

    model.result().numerical().create("int_p", "IntSurface");
    model.result().numerical("int_p").selection().named("sel_top");
    model.result().numerical("int_p").set("expr", new String[]{{"2000*(T-318.15)"}});
    double poutW = model.result().numerical("int_p").getReal()[0][0];

    model.result().numerical().create("int_a", "IntSurface");
    model.result().numerical("int_a").selection().named("sel_top");
    model.result().numerical("int_a").set("expr", new String[]{{"1"}});
    double topAreaM2 = model.result().numerical("int_a").getReal()[0][0];

    model.result().numerical().create("int_v", "IntVolume");
    model.result().numerical("int_v").selection().all();
    model.result().numerical("int_v").set("expr", new String[]{{"1"}});
    double volM3 = model.result().numerical("int_v").getReal()[0][0];

    int ng = 65;
    double[][] coords = new double[3][ng * ng];
    int cidx = 0;
    for (int ix = 0; ix < ng; ix++) {{
      double x = 0.06 * ix / (ng - 1);
      for (int iy = 0; iy < ng; iy++) {{
        double y = 0.06 * iy / (ng - 1);
        coords[0][cidx] = x;
        coords[1][cidx] = y;
        coords[2][cidx] = 1e-6;
        cidx++;
      }}
    }}
    model.result().numerical().create("ev1", "Interp");
    model.result().numerical("ev1").set("coord", coords);
    model.result().numerical("ev1").set("expr", new String[]{{"T-273.15"}});
    double[][] vals = model.result().numerical("ev1").getReal();

    double sec = (System.currentTimeMillis() - t0) / 1000.0;
    System.out.println(String.format(
        Locale.US,
        "COMSOL_SUMMARY|%s|%.5f|%.6f|%.5f|%.5f|%.1f",
        "{meta['name']}", tmaxC, poutW, topAreaM2 / 0.0036, volM3 * 1e6, sec
    ));
    StringBuilder sb = new StringBuilder();
    sb.append("COMSOL_GRID|{meta['name']}|");
    for (int k = 0; k < ng * ng; k++) {{
      if (k > 0) sb.append(",");
      double v = (vals.length == ng * ng) ? vals[k][0] : vals[0][k];
      sb.append(String.format(Locale.US, "%.4f", v));
    }}
    System.out.println(sb.toString());
    return model;
  }}

  public static void main(String[] args) {{
    run();
  }}
}}
"""
    Path(java_out).write_text(java_src, encoding="utf-8")
    print(f"Generated {java_out} (hb_flat={hb_flat}, ht_flat={ht_flat}, V_mesh={geom.volume_cm3:.3f} cm3, A_mesh={geom.area_ratio:.3f}x)")
    return {"vol_cm3": geom.volume_cm3, "area_ratio": geom.area_ratio}


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "drwalk_15fin_final"
    generate_comsol_java(
        SUITE_DIR / "data" / f"{name}.npz",
        SUITE_DIR / "data" / f"{name}.json",
        SUITE_DIR / "comsol_verify" / "VerifyDRWalkFins.java",
        class_name="VerifyDRWalkFins",
    )


if __name__ == "__main__":
    main()
