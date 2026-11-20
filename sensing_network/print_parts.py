"""
Watertight CSG build of the three print parts (node / link / resistor).

Uses manifold3d, which guarantees closed, manifold output. Every invariant that
matters for a clean multi-material slice is checked here and raises RuntimeError
instead of silently writing a bad file:

  * each part is a valid, non-empty, closed solid with 0 open edges;
  * nothing is below the bed (z >= 0);
  * the link solid has the nodes, the resistor traces and the pins subtracted,
    so no volume is claimed by two materials;
  * the resistor traces are fully enclosed by link + node, except the pins.
"""

import numpy as np
import pyvista as pv

Z_HAT = np.array([0.0, 0.0, 1.0])

# Smallest feature a slicer's vertex welding will keep apart (CuraEngine melts
# vertices closer than ~30 um).
MIN_FEATURE_MM = 0.03

# Link surfaces keep this gap to the nodes and traces (must exceed MIN_FEATURE_MM).
CLEARANCE_MM = 0.10  # must be a multiple of SNAP_MM so grown faces stay on the grid

# Circular segments of the revolved nodes (keeps ring edges above MIN_FEATURE_MM).
NODE_SEGMENTS = 96

# Trace coordinates are snapped to this grid so near-coincident faces coincide exactly.
SNAP_MM = 0.05


def _affine(origin, ax_x, ax_y, ax_z):
    """3x4 matrix for manifold3d: columns are the images of x, y, z, then offset."""
    return np.array(
        [
            [ax_x[0], ax_y[0], ax_z[0], origin[0]],
            [ax_x[1], ax_y[1], ax_z[1], origin[1]],
            [ax_x[2], ax_y[2], ax_z[2], origin[2]],
        ],
        dtype=float,
    )


def _box(m3, center, size_x, size_y, size_z, ax_x, ax_y, ax_z):
    return m3.Manifold.cube([size_x, size_y, size_z], True).transform(
        _affine(center, ax_x, ax_y, ax_z)
    )


def _cylinder(m3, p0, p1, radius, segments):
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = p1 - p0
    length = np.linalg.norm(d)
    u = d / length
    ref = Z_HAT if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v = np.cross(u, ref)
    v /= np.linalg.norm(v)
    w = np.cross(u, v)
    cyl = m3.Manifold.cylinder(length, radius, radius, segments, True)  # along +z
    return cyl.transform(_affine((p0 + p1) / 2, v, w, u))


def _unite(items):
    out = items[0]
    for it in items[1:]:
        out = out + it
    return out


def _to_polydata(man):
    mesh = man.to_mesh()
    verts = np.asarray(mesh.vert_properties)[:, :3].astype(float)
    tris = np.asarray(mesh.tri_verts)
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).astype(np.int64).ravel()
    return pv.PolyData(verts, faces)


def weld_check(name, mesh, tol=MIN_FEATURE_MM):
    """
    Emulate what a vertex-welding slicer does to the mesh (CuraEngine merges
    vertices closer than ~30 um): fuse close vertices, drop the triangles that
    collapse, then require that the result is still a clean closed surface.
    Raises RuntimeError if welding would break the part. Returns a summary.
    """
    from collections import Counter

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.points, float)
    F = mesh.faces.reshape(-1, 4)[:, 1:]
    n = len(V)

    def components(faces, count):
        e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(count, count))
        return connected_components(g, directed=False)[1]

    pairs = cKDTree(V).query_pairs(tol, output_type="ndarray")
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    n_w, lab = connected_components(g, directed=False)
    W = lab[F]
    keep = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    W = W[keep]

    edges = Counter()
    for f in W:
        for i in range(3):
            edges[tuple(sorted((f[i], f[(i + 1) % 3])))] += 1
    bad_edges = sum(1 for c in edges.values() if c != 2)
    dup_faces = len(W) - len({tuple(sorted(f)) for f in W})

    cnt = np.bincount(lab)
    Vw = np.stack([np.bincount(lab, V[:, k]) / cnt for k in range(3)], axis=1)
    t = Vw[W]
    vol_after = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)
    t0 = V[F]
    vol_before = float(np.einsum("ij,ij->i", t0[:, 0], np.cross(t0[:, 1], t0[:, 2])).sum() / 6)
    shells_before = len(set(components(F, n)[np.unique(F)]))
    shells_after = len(set(components(W, n_w)[np.unique(W)]))

    problems = []
    if bad_edges:
        problems.append(f"{bad_edges} non-manifold edges after welding")
    if dup_faces:
        problems.append(f"{dup_faces} duplicate faces after welding")
    if abs(vol_after - vol_before) > 1e-3 * abs(vol_before):
        problems.append(f"volume changes {vol_before:.2f} -> {vol_after:.2f} mm^3 after welding")
    if shells_after != shells_before:
        problems.append(f"shell count changes {shells_before} -> {shells_after} after welding")
    if problems:
        raise RuntimeError(f"{name}: a welding slicer would corrupt this mesh: " + "; ".join(problems))
    return dict(shells=int(shells_before), degenerate_after_weld=int((~keep).sum()))


def build_print_parts(
    nodes,
    links,
    node_positions,
    node_radius,
    link_radius,
    node_center_z,
    link_axis_z,
    h_paths_all,
    v_boxes_all,
    resistor_links,
    pin_nodes,
    pin_radius=2.0,
    pin_length=6.0,
    h_width=0.5,
    v_width=1.0,
    sphere_segments=64,
    cyl_segments=48,
):
    """Returns ({'node','link','resistor'} -> pv.PolyData, report dict)."""
    import manifold3d as m3

    P = np.asarray(node_positions, float)

    def trim_bed(man):
        return man.trim_by_plane((0.0, 0.0, 1.0), 0.0)

    # nodes: spheres with a flat base, built as a revolved profile so the
    # tessellation has no pole fans or cap slivers (a trimmed UV sphere does).
    def nodes_for(radius):
        t0 = np.arcsin(-node_center_z / radius)  # polar angle where the sphere meets z = 0
        # Stop the arc 5 degrees short of the pole and close with a tiny flat top
        # (1.7 mm wide, 0.04 mm lower than a true sphere). A true apex would put
        # the last ring's edges below the slicer weld distance.
        arc = np.linspace(t0, np.radians(85.0), 48)
        prof = [(0.0, 0.0)] + [
            (radius * np.cos(a), node_center_z + radius * np.sin(a)) for a in arc
        ]
        prof.append((0.0, prof[-1][1]))
        proto = m3.Manifold.revolve(m3.CrossSection([np.array(prof)]), NODE_SEGMENTS)
        return _unite([proto.translate((P[i][0], P[i][1], 0.0)) for i in nodes])

    node_solid = nodes_for(node_radius)

    # links: round bars with a flat underside, extruded from an exact profile so
    # the flat's corners land precisely on z = 0 (trimming a polygonal cylinder
    # at z = 0 cuts it a few microns from a vertex and leaves micron edges).
    chord = np.sqrt(link_radius**2 - link_axis_z**2)  # half-width of the flat underside
    t_flat = np.arctan2(-link_axis_z, chord)  # angle of the chord corners (negative)
    arc_t = np.linspace(t_flat, np.pi - t_flat, 55)
    bar_profile = [(link_radius * np.cos(t), link_radius * np.sin(t)) for t in arc_t]
    bar_profile[0] = (chord, -link_axis_z)
    bar_profile[-1] = (-chord, -link_axis_z)
    bar_section = m3.CrossSection([np.array(bar_profile)])

    def bar(a, b):
        a = np.array([a[0], a[1], link_axis_z], float)
        b = np.array([b[0], b[1], link_axis_z], float)
        d = b - a
        length = np.linalg.norm(d)
        u = d / length
        side = np.cross(u, Z_HAT)
        side /= np.linalg.norm(side)
        # profile x -> side, profile y -> world z, extrusion axis -> u
        return m3.Manifold.extrude(bar_section, length).transform(_affine(a, side, Z_HAT, u))

    link_raw = _unite([bar(P[s], P[t]) for s, t in links])

    shift = np.array([0.0, 0.0, link_axis_z])  # design frame (link axis = 0) -> print frame

    def traces_for(delta):
        """Axis-aligned trace boxes built in exact integer grid units (1 unit =
        SNAP_MM) and scaled once at the end. Faces that should coincide are then
        bit-identical, so the boolean merges them cleanly; nearly-coincident
        float faces make it emit vertices tens of microns off."""
        d_u = int(round(delta / SNAP_MM))
        hw_u = int(round(h_width / 2 / SNAP_MM))
        vw_u = int(round(v_width / 2 / SNAP_MM))
        to_u = lambda x: np.round(np.asarray(x, float) / SNAP_MM)

        def box(lo, hi):
            return m3.Manifold.cube(list(hi - lo), False).translate(list(lo))

        parts = []
        for h_paths in h_paths_all:
            for h_path in h_paths:
                pts = to_u(np.array(h_path, float) + shift)
                for i in range(1, len(pts)):
                    a, b = pts[i - 1], pts[i]
                    if np.allclose(a, b):
                        continue
                    if np.count_nonzero(np.abs(b - a) > 1e-9) != 1:
                        raise ValueError(
                            "trace segment is not axis-aligned; the grid-snapped "
                            "builder only supports axis-aligned planar layouts"
                        )
                    parts.append(box(np.minimum(a, b) - hw_u - d_u, np.maximum(a, b) + hw_u + d_u))
        for v_boxes, (s, t) in zip(v_boxes_all, resistor_links):
            d = P[t] - P[s]
            if np.count_nonzero(np.abs(d[:2]) > 1e-9) != 1:
                raise ValueError("link is not axis-aligned; see traces_for")
            for vb in v_boxes:
                vb = np.array(vb, float)
                c = to_u(vb.mean(axis=0) + shift)
                z0, z1 = to_u(vb[0][2] + shift[2]), to_u(vb[1][2] + shift[2])
                if z0 == z1:
                    continue
                lo = np.array([c[0] - vw_u, c[1] - vw_u, min(z0, z1)]) - d_u
                hi = np.array([c[0] + vw_u, c[1] + vw_u, max(z0, z1)]) + d_u
                parts.append(box(lo, hi))
        return _unite(parts).scale([SNAP_MM] * 3)

    def pins_for(delta):
        """Terminal pins: cylinder plus a web down to the bed, grown by `delta`."""
        parts = []
        for n in pin_nodes:
            nbrs = [t if s == n else s for s, t in links if n in (s, t)]
            mean_vec = np.mean([P[m] - P[n] for m in nbrs], axis=0)
            mean_vec[2] = 0.0
            mean_vec /= np.linalg.norm(mean_vec)
            p0 = np.array([P[n][0], P[n][1], link_axis_z])
            p1 = p0 - (node_radius + pin_length + delta) * mean_vec
            length = np.linalg.norm(p1 - p0)
            cyl = _cylinder(m3, p0, p1, pin_radius + delta, cyl_segments)
            web = _box(
                m3,
                (p0 + p1) / 2 - np.array([0.0, 0.0, link_axis_z / 2]),
                length,
                2 * (pin_radius + delta),
                link_axis_z,
                -mean_vec,
                np.cross(mean_vec, Z_HAT),
                Z_HAT,
            )
            parts.append(trim_bed(cyl + web) if delta == 0 else cyl + web)
        return _unite(parts) if parts else None

    traces = traces_for(0.0)
    pins = pins_for(0.0)
    resistor_solid = trim_bed(traces + pins if pins is not None else traces)

    # Nothing is owned by two materials: carve the conductors out of the link,
    # leaving a small clearance so the parts never touch or overlap (coincident
    # touching shells are a classic source of slicer "errors").
    cut_traces = traces_for(CLEARANCE_MM)
    cut_pins = pins_for(CLEARANCE_MM)
    cutter = cut_traces + cut_pins if cut_pins is not None else cut_traces
    link_solid = link_raw - nodes_for(node_radius + CLEARANCE_MM) - cutter

    # Boolean cuts can still leave micron-scale edges. Collapse anything below
    # the slicer weld distance; surfaces move by <= the tolerance, which is
    # smaller than the clearance, so no overlap can reappear (checked below).
    link_solid = link_solid.simplify(MIN_FEATURE_MM)
    resistor_solid = resistor_solid.simplify(MIN_FEATURE_MM)

    # ---- invariants ----------------------------------------------------
    report = {}
    for name, man in (
        ("node", node_solid),
        ("link", link_solid),
        ("resistor", resistor_solid),
    ):
        if man.status() != m3.Error.NoError or man.is_empty():
            raise RuntimeError(f"{name}: invalid solid ({man.status()})")
        bb = man.bounding_box()  # (xmin, ymin, zmin, xmax, ymax, zmax)
        if bb[2] < -1e-6:
            raise RuntimeError(f"{name}: dips below the bed (zmin={bb[2]})")
        report[name] = dict(
            volume=float(man.volume()), zmin=float(bb[2]), zmax=float(bb[5])
        )

    overlap = (link_solid ^ (node_solid + resistor_solid)).volume()  # ^ is intersection
    if overlap > 1e-3:
        raise RuntimeError(f"link still overlaps conductive parts by {overlap:.4f} mm^3")
    report["link_conductor_overlap_mm3"] = float(overlap)

    outside = traces - link_raw - node_solid
    leak = (outside - pins).volume() if pins is not None else outside.volume()
    if leak > 1e-3:
        raise RuntimeError(f"resistor traces protrude from the links by {leak:.4f} mm^3")
    report["trace_leak_mm3"] = float(leak)

    parts = {
        "node": _to_polydata(node_solid),
        "link": _to_polydata(link_solid),
        "resistor": _to_polydata(resistor_solid),
    }
    for name, mesh in parts.items():
        if mesh.n_open_edges != 0:
            raise RuntimeError(f"{name}: {mesh.n_open_edges} open edges after export")
        report[name].update(weld_check(name, mesh))
    return parts, report
