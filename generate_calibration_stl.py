"""
Resistivity calibration coupon for the sensing network (conductive PLA only).

Prints flat at z = 0 in ONE conductive material. Four test features that use the
same cross-sections the resistor traces use:

  H20 / H40 : 0.5 mm round trace, 20 and 40 mm long   -> horizontal ohm/mm
  V6  / V12 : 1.2 x 1.2 mm square column, 6 and 12 mm -> vertical ohm/mm

Each pair is measured separately and the slope (delta R / delta L) is used, so
probe/contact resistance cancels out.

    python generate_calibration_stl.py [--out result/calibration_traces.stl]
"""
import argparse
import os

import numpy as np
import manifold3d as m
import trimesh

H_DIAM = 0.5       # must match h_width in sonify_pipeline.py
V_BOX = 1.2        # must match vertical_box_width in sonify_pipeline.py
PAD = 6.0          # probe pad size (mm)
PAD_T = 1.2        # probe pad thickness (mm)
SEG = 48


def box(x0, x1, y0, y1, z0, z1):
    return m.Manifold.cube((x1 - x0, y1 - y0, z1 - z0)).translate((x0, y0, z0))


def h_bar(y, length):
    """Round trace along +X between two pads. Pad inner faces are `length` apart."""
    x_a, x_b = PAD, PAD + length
    r = H_DIAM / 2
    bar = (
        m.Manifold.cylinder(length + 2.0, r, r, SEG)  # 1 mm overlap into each pad
        .rotate((0, 90, 0))
        .translate((x_a - 1.0, y, r))
    )
    pad_a = box(0, x_a, y - PAD / 2, y + PAD / 2, 0, PAD_T)
    pad_b = box(x_b, x_b + PAD, y - PAD / 2, y + PAD / 2, 0, PAD_T)
    return pad_a + bar + pad_b


def v_col(y, height):
    """Square column standing on a base pad; probe the pad and the column top."""
    x0 = PAD / 2 - V_BOX / 2
    base = box(0, PAD, y - PAD / 2, y + PAD / 2, 0, PAD_T)
    col = box(x0 + 1.0, x0 + 1.0 + V_BOX, y - V_BOX / 2, y + V_BOX / 2, 0, PAD_T + height)
    return base + col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join("result", "calibration_traces.stl"))
    a = ap.parse_args()

    gap = PAD + 3.0
    parts = [
        h_bar(0 * gap, 20.0),
        h_bar(1 * gap, 40.0),
        v_col(2 * gap, 6.0),
        v_col(3 * gap, 12.0),
    ]
    solid = m.Manifold.batch_boolean(parts, m.OpType.Add)
    mesh = solid.to_mesh()
    tm = trimesh.Trimesh(vertices=np.asarray(mesh.vert_properties)[:, :3], faces=np.asarray(mesh.tri_verts), process=True)
    tm.apply_translation([0, -tm.bounds[0][1], 0])  # y starts at 0

    assert tm.is_watertight and tm.is_winding_consistent, "mesh not watertight"
    assert tm.bounds[0][2] >= -1e-9, "mesh dips below the bed"
    assert len(tm.split(only_watertight=False)) == 4, "expected 4 separate coupons"

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    tm.export(a.out)
    b = tm.bounds
    print(f"wrote {a.out}")
    print(f"  size {b[1][0]-b[0][0]:.1f} x {b[1][1]-b[0][1]:.1f} x {b[1][2]:.1f} mm, z min {b[0][2]:.3f}")
    print(f"  volume {tm.volume:.0f} mm^3, watertight, 4 shells")


if __name__ == "__main__":
    main()
