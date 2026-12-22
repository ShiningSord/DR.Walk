"""Generate native COMSOL Multiphysics 6.2 CAD Java verifier for DR.Walk 15x15 sculpted pin array.

Builds the exact 3.0 mm flat copper baseplate + 225 exact 90-degree vertical copper Block pins +
Union + 15 imprinted V100 macros on z = 0 (exact P_out = 249.000000 W).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np

SUITE_DIR = Path(__file__).resolve().parent.parent


def generate_comsol_pin_java(
    design_npz: Path,
    design_json: Path,
    java_out: Path,
    class_name: str = "VerifyDRWalkPins",
    mesh_size: int = 5,
) -> None:
    data = np.load(design_npz)
    meta = json.loads(Path(design_json).read_text(encoding="utf-8"))

    cx = data["cx"]
    cy = data["cy"]
    w_ij = data["w_ij"]
    h_ij = data["h_ij"]
    h_base = float(meta["config"]["h_base"])

    pin_rows = []
    for i in range(len(cx)):
        for j in range(len(cy)):
            w = float(w_ij[i, j])
            x0 = float(cx[i] - 0.5 * w)
            y0 = float(cy[j] - 0.5 * w)
            dh = float(h_ij[i, j] - h_base)
            pin_rows.append(f"    {{{x0:.8f}, {y0:.8f}, {w:.8f}, {dh:.8f}}}")
    pins_java = ",\n".join(pin_rows)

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
  static final double[][] PINS = {{
{pins_java}
  }};

  public static Model run() {{
    long t0 = System.currentTimeMillis();
    Model model = ModelUtil.create("M_{class_name}");
    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 3);
    model.component("comp1").mesh().create("mesh1");

    model.component("comp1").geom("geom1").create("base", "Block");
    model.component("comp1").geom("geom1").feature("base").set("size", new double[]{{0.06, 0.06, {h_base:.8f}}});

    String[] parts = new String[1 + PINS.length];
    parts[0] = "base";
    for (int p = 0; p < PINS.length; p++) {{
      String tag = "pin_" + p;
      model.component("comp1").geom("geom1").create(tag, "Block");
      model.component("comp1").geom("geom1").feature(tag).set("pos", new double[]{{PINS[p][0], PINS[p][1], {h_base:.8f}}});
      model.component("comp1").geom("geom1").feature(tag).set("size", new double[]{{PINS[p][2], PINS[p][2], PINS[p][3]}});
      parts[p + 1] = tag;
    }}
    model.component("comp1").geom("geom1").create("uni1", "Union");
    model.component("comp1").geom("geom1").feature("uni1").selection("input").set(parts);
    model.component("comp1").geom("geom1").feature("uni1").set("intbnd", false);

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
    print(f"Generated {java_out} with {len(pin_rows)} exact vertical pins (V_mesh={meta['vol_cm3']:.3f} cm3)")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "drwalk_15x15pin_final"
    generate_comsol_pin_java(
        SUITE_DIR / "data" / f"{name}.npz",
        SUITE_DIR / "data" / f"{name}.json",
        SUITE_DIR / "comsol_verify" / "VerifyDRWalkPins.java",
        class_name="VerifyDRWalkPins",
    )


if __name__ == "__main__":
    main()
