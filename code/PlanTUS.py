#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PlanTUS core functions
======================

Dependencies
------------------
- SimNIBS
- potpourri3d (optional — exact geodesic distances for erode_metric();
  falls back to an approximate edge-graph method if not installed)

"""

from __future__ import annotations

import os
import re
import glob
import shutil
import subprocess
from typing import List, Optional, Sequence, Tuple

import numpy as np
import nibabel as nib
import simnibs


# -----------------------------------------------------------------------------
# Basic NIfTI ops
# -----------------------------------------------------------------------------

def _load_nii(path: str) -> Tuple[nib.Nifti1Header, np.ndarray, np.ndarray]:
    """Load a NIfTI file as float64 array.

    Squeezes a trailing singleton 4th dimension if present (some tools,
    including SimNIBS' charm, write ``final_tissues.nii.gz`` as
    (X, Y, Z, 1) rather than plain (X, Y, Z)) so every downstream helper
    built on this function works with a consistent 3D shape.

    Returns
    -------
    header : nib.Nifti1Header
    data : (X,Y,Z) ndarray float64
    affine : (4,4) ndarray
    """
    img = nib.load(path)
    data = img.get_fdata()  # float64
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    return img.header, data, img.affine


def save_like(ref_header: nib.Nifti1Header, ref_affine: np.ndarray, data: np.ndarray, out_path: str) -> None:
    """Save `data` to NIfTI using `ref_header` and `ref_affine` for geometry.

    Parameters
    ----------
    ref_header : nib.Nifti1Header
        Header from a reference image. A copy is used.
    ref_affine : ndarray, shape (4,4)
        Affine transform mapping voxel indices to world (mm).
    data : ndarray
        Array to save. Will be written as float32 unless boolean/integer.
    out_path : str
        Destination path (".nii" or ".nii.gz").
    """
    hdr = ref_header.copy()
    dtype = np.float32
    if data.dtype == bool:
        data = data.astype(np.uint8)
        dtype = np.uint8
    elif np.issubdtype(data.dtype, np.integer):
        dtype = data.dtype
    img = nib.Nifti1Image(np.asarray(data, dtype=dtype), ref_affine, header=hdr)
    nib.save(img, out_path)


def threshold_nifti(in_path: str, thr: float, out_path: str) -> None:
    """Threshold image: values >= `thr` are kept, others set to 0.

    """
    hdr, data, aff = _load_nii(in_path)
    out = np.where(data >= float(thr), data, 0.0)
    save_like(hdr, aff, out.astype(np.float32), out_path)


def binarize_nifti(in_path: str, out_path: str) -> None:
    """Binarize image: any non-zero voxel becomes 1.

    """
    hdr, data, aff = _load_nii(in_path)
    out = (data != 0).astype(np.uint8)
    save_like(hdr, aff, out, out_path)


def subtract_nifti(in_a: str, in_b: str, out_path: str) -> None:
    """Voxelwise subtraction: ``out = A - B``.

    """
    hdr_a, A, aff_a = _load_nii(in_a)
    _, B, _ = _load_nii(in_b)
    save_like(hdr_a, aff_a, (A - B).astype(np.float32), out_path)


def _seal_cropped_fov_faces(vol: np.ndarray, threshold: float = 0.05):
    """Seal (set to True/tissue) any image face where a meaningful
    fraction of voxels are already tissue — a strong signal that the
    field of view is cropped through anatomy at that face (e.g. a T1
    that doesn't extend far past the neck), rather than ending in
    genuinely open exterior space around the head.

    Why this matters: air-filled cavities (sinuses, etc.) are
    anatomically connected to the outside via the nasal/oral airway.
    ``scipy.ndimage.binary_fill_holes`` only fills background regions
    that are NOT reachable from the image border — so if that airway
    happens to reach a cropped face (a real risk whenever the FOV ends
    partway down the neck, since the airway runs right through there),
    the entire connected cavity system escapes detection as a "hole",
    even though it's a genuine anatomical cavity that should be found.
    Confirmed directly on real data: one face showed ~49% tissue
    (a crop straight through the neck) while the other five showed
    ~0% (genuinely open exterior) — sealing just that one face let
    binary_fill_holes correctly capture the ~100,000-voxel connected
    sinus/airway system that was otherwise being missed entirely.

    A genuinely open exterior face should have ~0% tissue touching it
    (there's empty space between the head and the edge of the FOV);
    threshold=0.05 leaves comfortable margin above that while still
    catching a crop through anatomy, which tends to show a much larger
    fraction (near-symmetric cuts through a mix of tissue/air, as seen
    on the real data above, showed ~49%).

    Returns the sealed volume and the list of face index-tuples that
    were sealed (so the caller can undo the seal in that specific
    region afterward — this is only meant to influence connectivity
    for hole-detection, not to actually add tissue there).
    """
    sealed = vol.copy()
    sealed_faces = []
    for axis in range(3):
        for sl in (slice(0, 1), slice(-1, None)):
            idx = [slice(None)] * 3
            idx[axis] = sl
            idx = tuple(idx)
            if vol[idx].mean() > threshold:
                sealed[idx] = True
                sealed_faces.append(idx)
    return sealed, sealed_faces


def _fill_holes_axial(vol: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Fill holes slice by slice (2-D) along the voxel axis that runs
    closest to world superior-inferior (found from the affine, so this is
    orientation-agnostic: it works for LAS/RAS, FreeSurfer-style LIA,
    oblique volumes, ...).

    Why: the paranasal sinuses, nasal cavity and pharynx form one air
    system that is open to the outside (nostrils, and often the airway
    running out of the bottom of the segmented neck). In 3-D that makes
    them part of the exterior, so ``binary_fill_holes`` on the volume
    never treats them as holes — confirmed on a SimNIBS example subject
    (ernie), where the 3-D fill recovered only ~8 mL of air (essentially
    just the mastoids) while ~99 mL of cavity was present, leaving the
    skin over the frontal sinuses unmarked. In an axial slice, however,
    the same cavities are enclosed by tissue all around (above the
    nostril level), so a 2-D fill captures them.
    """
    from scipy import ndimage

    axis = int(np.argmax(np.abs(affine[2, :3])))
    out = np.zeros_like(vol, dtype=bool)
    for k in range(vol.shape[axis]):
        idx = [slice(None)] * 3
        idx[axis] = k
        idx = tuple(idx)
        out[idx] = ndimage.binary_fill_holes(vol[idx])
    return out


# -----------------------------------------------------------------------------
# NIfTI → surface mesh via marching cubes (formerly mri_tessellate/mris_convert)
# -----------------------------------------------------------------------------

def _marching_cubes_from_binary_volume(vol_path: str,
                                       isovalue: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Extract a triangular surface from a (binary) volume using marching cubes.

    Parameters
    ----------
    vol_path : str
        Path to NIfTI volume. Typically binary (0/1). The affine is used to
        place vertices in world (mm) space.
    isovalue : float, default=0.5
        Iso-surface value.

    Returns
    -------
    vertices_mm : (N, 3) float32
        Vertex coordinates in **mm** (world) space.
    faces : (M, 3) int32
        Triangle indices.
    """

    from simnibs.segmentation.marching_cube import marching_cube  # type: ignore

    img = nib.load(vol_path)
    vol = img.get_fdata()
    if len(vol.shape) == 4:
        vol = vol[:,:,:,0]
    aff = img.affine

    mesh, faces = marching_cube(vol.astype(np.float32), affine=aff)
    verts_mm = mesh.nodes.node_coord
    tri_mask = (mesh.elm.elm_type == 2).ravel()
    faces = mesh.elm.node_number_list[tri_mask, :3].astype(np.int32) - 1  # (M, 3)

    return mesh, verts_mm, faces.astype(np.int32)


def _write_gifti_surface(vertices_mm: np.ndarray, faces: np.ndarray, out_gii: str) -> None:
    """Write a GIFTI surface (*.surf.gii) from vertices and faces.

    Uses NiBabel's GIFTI writer. Headers are minimal.
    """
    from nibabel.gifti import GiftiImage, GiftiDataArray

    # Build data arrays; let NiBabel derive datatype from data
    coords_da = GiftiDataArray(
        data=np.asarray(vertices_mm, dtype=np.float32),
        intent="NIFTI_INTENT_POINTSET",
        datatype=nib.nifti1.data_type_codes['NIFTI_TYPE_FLOAT32'],
        )

    faces_da = GiftiDataArray(
        data=np.asarray(faces, dtype=np.int32),
        intent="NIFTI_INTENT_TRIANGLE",
        datatype=nib.nifti1.data_type_codes['NIFTI_TYPE_INT32'],
        )

    gii = GiftiImage(darrays=[coords_da, faces_da])

    nib.save(gii, out_gii)


# -----------------------------------------------------------------------------
# Scene templating
# -----------------------------------------------------------------------------

def create_scene(scene_template_filepath: str,
                 output_filepath: str,
                 scene_variable_names: Sequence[str],
                 scene_variable_values: Sequence[str]) -> None:
    """Create a scene file by replacing placeholders.

    Parameters
    ----------
    scene_template_filepath : str
        Path to a template *.scene file containing placeholders.
    output_filepath : str
        Destination path for the filled-in scene.
    scene_variable_names : list[str]
        Strings to be replaced in the template (regex safe if possible).
    scene_variable_values : list[str]
        Replacement values, matched by index to names.
    """
    import re

    out_dir = os.path.split(output_filepath)[0]
    os.makedirs(out_dir, exist_ok=True)
    with open(scene_template_filepath, "r", encoding="utf-8") as f:
        txt = f.read()
    for name, val in zip(scene_variable_names, scene_variable_values):
        txt = re.sub(re.escape(name), str(val), txt)
    with open(output_filepath, "w", encoding="utf-8") as f:
        f.write(txt)


# -----------------------------------------------------------------------------
# Mesh conversions
# -----------------------------------------------------------------------------

def convert_simnibs_mesh_to_surfaces(simnibs_mesh_filepath: str,
                                     tags: Sequence[int],
                                     mesh_name: str,
                                     output_path: str,
                                     smoothing_iterations: int = 0) -> None:
    """Extract tagged compartment from SimNIBS mesh and write as STL + GIFTI.

    Parameters
    ----------
    simnibs_mesh_filepath : str
        Path to *.msh created by SimNIBS/charm.
    tags : sequence of int
        Region tags to keep (e.g. 1005=skin, 1007=skull, ...).
    mesh_name : str
        Basename for output files.
    output_path : str
        Destination directory.
    smoothing_iterations : int, optional
        Number of Taubin-smoothing iterations to apply to the surface
        before writing it out (default 0 = no smoothing, preserving
        the raw SimNIBS-extracted geometry exactly as before). Uses
        the same trimesh.smoothing.filter_taubin call (lamb=0.5,
        nu=0.5) already used elsewhere in this module (see
        stl_from_nii) — Taubin rather than plain Laplacian smoothing,
        since Laplacian shrinks/drifts small or coarsely-triangulated
        meshes, which Taubin's alternating pos/neg steps largely
        avoid. A small number of iterations (a handful, not the 10
        used for the much smaller/coarser air-cavity or ROI meshes
        elsewhere) is enough to knock down segmentation-level mesh
        noise on a surface this size without eroding real anatomical
        detail (nose, ears, eye sockets).

    Outputs
    -------
    * ``{mesh_name}.stl`` STL surface
    * ``{mesh_name}.surf.gii`` GIFTI surface
    """
    from simnibs import mesh_io

    os.makedirs(output_path, exist_ok=True)

    # Load mesh
    mesh = mesh_io.read_msh(simnibs_mesh_filepath).crop_mesh(tags=list(tags))

    # Write GIFTI surface -----------------------------------------------------
    gii_out = os.path.join(output_path, f"{mesh_name}.surf.gii")

    # Optional: ensure consistent triangle winding
    if hasattr(mesh, "fix_tr_node_ordering"):
        mesh.fix_tr_node_ordering()

    # Vertices: (N, 3)
    vertices = mesh.nodes.node_coord.astype(np.float32)

    # Faces: filter triangles (elm_type==2), take first 3 node indices, convert 1-based -> 0-based
    tri_mask = (mesh.elm.elm_type == 2).ravel()
    faces = mesh.elm.node_number_list[tri_mask, :3].astype(np.int32) - 1  # (M, 3)

    if smoothing_iterations > 0:
        import trimesh
        tmesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        trimesh.smoothing.filter_taubin(tmesh, lamb=0.5, nu=0.5, iterations=smoothing_iterations)
        vertices = np.asarray(tmesh.vertices, dtype=np.float32)
        faces = np.asarray(tmesh.faces, dtype=np.int32)

    # write gifti
    _write_gifti_surface(vertices, faces, gii_out)

    # Write STL directly ------------------------------------------------------
    stl_out = os.path.join(output_path, f"{mesh_name}.stl")
    if smoothing_iterations > 0:
        # Keep the STL consistent with the (now smoothed) GIFTI above,
        # rather than writing the original unsmoothed mesh.
        tmesh.export(stl_out)
    else:
        mesh_io.write_stl(mesh, stl_out)


def surf_gii_to_stl_with_simnibs(in_gii: str, out_stl: str, tag: int = 1):
    """
    Convert a .surf.gii surface to .stl using SimNIBS mesh_io.

    Parameters
    ----------
    in_gii : str
        Path to input GIfTI surface file (.surf.gii)
    out_stl : str
        Path to output STL file
    tag : int
        Element tag ID (default=1). Used by SimNIBS to group triangles.
    """
    from simnibs.mesh_tools import mesh_io as mio

    # Load GIfTI
    gii = nib.load(in_gii)
    coords = gii.darrays[0].data.astype(np.float64)
    faces  = gii.darrays[1].data.astype(np.int32) + 1  # SimNIBS expects 1-based indices

    # Create mesh
    msh = mio.Msh()
    msh.nodes.node_coord = coords
    msh.elm.add_triangles(faces, tag)

    # Write STL
    mio.write_stl(msh, out_stl)


# -----------------------------------------------------------------------------
# Surface metrics & helpers (Workbench + Nilearn)
# -----------------------------------------------------------------------------

def _load_gifti_mesh(surface_filepath: str):
    """Load a .surf.gii as (vertices, faces), and as a trimesh.Trimesh.

    Pure nibabel + trimesh — no Workbench involved. Assumes the standard
    two-darray GIFTI surface layout (pointset, then triangle list), which
    is what SimNIBS/charm, PlanTUS' own writers, and Workbench all use.
    """
    import trimesh

    gii = nib.load(surface_filepath)
    vertices = np.asarray(gii.darrays[0].data, dtype=np.float64)
    faces = np.asarray(gii.darrays[1].data, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return vertices, faces, mesh


def fraction_of_points_inside_volume(points_mm: np.ndarray, volume_filepath: str,
                                     margin_mm: float = 5.0) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fraction of `points_mm` (N,3, world mm) lying inside the world-space
    bounding box of a NIfTI volume (grown by `margin_mm`), plus that box's
    (min, max) corners. Uses nibabel's affine — the same convention the
    SimNIBS mesh, the ROI and all PlanTUS volume outputs use."""
    img = nib.load(volume_filepath)
    n = np.array(img.shape[:3]) - 1
    corners = np.array([[x, y, z] for x in (0, n[0]) for y in (0, n[1]) for z in (0, n[2])])
    world = nib.affines.apply_affine(img.affine, corners)
    lo, hi = world.min(axis=0) - margin_mm, world.max(axis=0) + margin_mm
    inside = np.all((points_mm >= lo) & (points_mm <= hi), axis=1)
    return float(inside.mean()), lo, hi


def check_t1_mesh_consistency(t1_filepath: str, skin_surf_filepath: str,
                              min_fraction: float = 0.95) -> bool:
    """Warn (never abort) if the skin surface doesn't lie inside the T1's
    world-space extent — i.e. the T1 and the SimNIBS mesh don't appear to
    share a coordinate space (typically: the T1 passed isn't the one charm
    was run on). Everything built on the T1 grid (slice views, focus
    volumes, scene files) would then be misplaced relative to the mesh.

    A skin surface derived from this T1 lies inside its FOV by construction
    (up to a voxel at a cropped edge, hence the margin); a genuine mismatch
    is typically tens of mm off, far beyond that.
    """
    vertices = np.asarray(nib.load(skin_surf_filepath).darrays[0].data, dtype=np.float64)
    frac, lo, hi = fraction_of_points_inside_volume(vertices, t1_filepath)
    if frac >= min_fraction:
        return True
    print("\n" + "!" * 78)
    print(f"WARNING: only {frac*100:.0f}% of the skin surface lies inside the T1's world-space extent.")
    print(f"  T1 extent (mm):   x[{lo[0]:.0f},{hi[0]:.0f}] y[{lo[1]:.0f},{hi[1]:.0f}] z[{lo[2]:.0f},{hi[2]:.0f}]")
    print(f"  skin extent (mm): x[{vertices[:,0].min():.0f},{vertices[:,0].max():.0f}] "
          f"y[{vertices[:,1].min():.0f},{vertices[:,1].max():.0f}] z[{vertices[:,2].min():.0f},{vertices[:,2].max():.0f}]")
    print("  The T1 and the SimNIBS mesh do not appear to share a coordinate space, so slice")
    print("  views and T1-grid outputs will be misaligned. Use the same T1 that charm was run")
    print("  on (e.g. m2m_<subject>/T1.nii.gz).")
    print("!" * 78 + "\n")
    return False


def _write_functional_gifti(values: np.ndarray, out_path: str, structure: Optional[str] = None) -> None:
    """Write a per-vertex scalar array as a .func.gii metric.

    Pure nibabel — replaces the old NIfTI-detour + ``-metric-convert``
    round trip through Workbench. One GiftiDataArray, one column per
    vertex, matching what Viewer.py / Workbench expect on read
    (``func.darrays[0].data``).
    """
    from nibabel.gifti import GiftiImage, GiftiDataArray

    values = np.ascontiguousarray(np.asarray(values, dtype=np.float32).ravel())
    da = GiftiDataArray(
        data=values,
        intent="NIFTI_INTENT_NONE",
        datatype=nib.nifti1.data_type_codes['NIFTI_TYPE_FLOAT32'],
    )
    gii = GiftiImage(darrays=[da])
    if structure is not None:
        gii.meta['AnatomicalStructurePrimary'] = structure
    nib.save(gii, out_path)


_surface_metrics_cache = {}  # (abspath, mtime) -> (coords, normals)


def compute_surface_metrics(surface_filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-vertex coordinates and normals for a GIFTI surface.

    Pure nibabel + trimesh — replaces the old
    ``-surface-coordinates-to-metric`` / ``-surface-normals`` Workbench
    round trip. Normals are trimesh's angle-weighted vertex normals; they
    won't be bit-identical to Workbench's algorithm but are equivalent
    for the ray-casting / angle checks PlanTUS uses them for.

    Results are cached in-process keyed by (file path, file mtime) —
    this gets called repeatedly on the same skin/skull surfaces across
    a single run (multiple metrics in the wrapper, plus once more at
    trajectory-generation time), and there's no reason to re-read the
    GIFTI and recompute trimesh normals from scratch each time. Cache
    is automatically invalidated if the underlying file changes.

    Returns
    -------
    coordinates : (N, 3) float
    normals : (N, 3) float
    """
    cache_key = (os.path.abspath(surface_filepath), os.path.getmtime(surface_filepath))
    cached = _surface_metrics_cache.get(cache_key)
    if cached is not None:
        return cached

    vertices, _, mesh = _load_gifti_mesh(surface_filepath)
    coords = np.asarray(vertices, dtype=float)
    norms = np.asarray(mesh.vertex_normals, dtype=float)
    _surface_metrics_cache[cache_key] = (coords, norms)
    return coords, norms


def create_metric_from_pseudo_nifti(metric_name: str,
                                    metric_values: Sequence[float],
                                    surface_filepath: str) -> None:
    """Save per-vertex values as a ``.func.gii`` metric for a surface.

    Parameters
    ----------
    metric_name : str
        Basename for outputs.
    metric_values : sequence of float
        One value per surface vertex.
    surface_filepath : str
        Path to the reference *.surf.gii.

    Outputs
    -------
    * ``{metric_name}_{surface_name}.func.gii``

    Pure nibabel — replaces the old NIfTI-proxy + ``-metric-convert``
    Workbench round trip. Kept the same name/signature so every call
    site in PlanTUS_wrapper.py needs no changes.
    """
    out_dir, fname = os.path.split(surface_filepath)
    surface_name = fname.replace(".surf.gii", "")
    out_path = os.path.join(out_dir, f"{metric_name}_{surface_name}.func.gii")

    values = np.asarray(metric_values, dtype=np.float32)
    n_verts = nib.load(surface_filepath).darrays[0].data.shape[0]
    if values.shape[0] != n_verts:
        raise ValueError(f"Number of metric values ({values.shape[0]}) does not match vertices ({n_verts}).")

    _write_functional_gifti(values, out_path)


def erode_metric(metric_filepath: str, surface_filepath: str, erosion_factor: float) -> None:
    """Erode a positive-valued metric/mask across the surface, in-place.

    Replaces Workbench's ``-metric-erode``. Computes true mesh geodesic
    distance from every *non-mask* (boundary) vertex using the heat
    method (Crane, Weischedel & Wardetzky, 2013) via ``potpourri3d``,
    and zeroes out mask vertices whose distance to the nearest boundary
    vertex is smaller than ``erosion_factor`` (mm) — the surface
    equivalent of a morphological erosion by that many mm.

    Falls back to an edge-graph Dijkstra approximation (shortest paths
    constrained to mesh edges) if ``potpourri3d`` isn't installed. That
    fallback is a valid approximation but systematically under-erodes by
    a small, growing-with-distance amount, since it can't cut diagonally
    across a triangle face the way a true geodesic can.
    Install the exact solver with: ``pip install potpourri3d``.
    """
    _, faces, mesh = _load_gifti_mesh(surface_filepath)

    values = np.asarray(nib.load(metric_filepath).darrays[0].data, dtype=np.float64)
    mask = values > 0

    if not mask.any() or mask.all():
        # Nothing to erode against (empty or whole-surface mask) — leave as is.
        _write_functional_gifti(values.astype(np.float32), metric_filepath)
        return

    # Boundary seeds = vertices immediately adjacent to the mask/non-mask
    # interface, taken from BOTH sides, so the source set brackets the
    # true continuous boundary rather than sitting systematically inside
    # it by up to one mesh edge. Using *every* exterior vertex as a
    # source (thousands of points, densely covering most of the mesh)
    # is both unnecessary and numerically unstable for the heat method
    # below — it makes the injected heat field nearly uniform almost
    # everywhere, which degrades the gradient it relies on.
    neighbors = mesh.vertex_neighbors
    inside_ring = set()
    for v in np.where(mask)[0]:
        for nb in neighbors[v]:
            if not mask[nb]:
                inside_ring.add(v)
                break
    outside_ring = {nb for v in inside_ring for nb in neighbors[v] if not mask[nb]}
    boundary_sources = np.asarray(sorted(inside_ring | outside_ring), dtype=np.int64)

    try:
        import potpourri3d as pp3d
        solver = pp3d.MeshHeatMethodDistanceSolver(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int32),
        )
        dist_to_boundary = solver.compute_distance_multisource(boundary_sources.tolist())
        # Heat method is a numerical approximation; can be slightly
        # negative right at/near source vertices — clip for safety.
        dist_to_boundary = np.clip(dist_to_boundary, 0.0, None)
    except ImportError:
        import warnings
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        warnings.warn(
            "potpourri3d not installed — erode_metric() is falling back to "
            "an edge-graph Dijkstra approximation, which slightly "
            "under-erodes relative to true geodesic distance. "
            "Install with `pip install potpourri3d` for exact results.",
            stacklevel=2,
        )

        n = len(mesh.vertices)
        edges = mesh.edges_unique
        lengths = mesh.edges_unique_length
        graph = csr_matrix(
            (np.concatenate([lengths, lengths]),
             (np.concatenate([edges[:, 0], edges[:, 1]]),
              np.concatenate([edges[:, 1], edges[:, 0]]))),
            shape=(n, n),
        )
        dist_to_boundary = dijkstra(graph, indices=boundary_sources, min_only=True)

    values_out = values.copy()
    values_out[mask & (dist_to_boundary < float(erosion_factor))] = 0

    _write_functional_gifti(values_out.astype(np.float32), metric_filepath)


# -----------------------------------------------------------------------------
# Geometry intersections
# -----------------------------------------------------------------------------

def load_stl(stl_filepath: str):
    """Load an STL file as VTK PolyData.

    Raises
    ------
    ValueError
        If the STL has zero points.
    """
    import vtk  # type: ignore

    reader = vtk.vtkSTLReader()
    reader.SetFileName(stl_filepath)
    reader.Update()
    poly = reader.GetOutput()
    if poly.GetNumberOfPoints() == 0:
        raise ValueError(f"No point data could be loaded from '{stl_filepath}'")
    return poly


def compute_vector_mesh_intersections(points: np.ndarray,
                                      vectors: np.ndarray,
                                      mesh_filepath: str,
                                      vector_length: float) -> List[List[Tuple[float, float, float]]]:
    """Intersect rays with a triangular mesh.

    Parameters
    ----------
    points : (N, 3) float
        Ray origins.
    vectors : (N, 3) float
        Ray directions (will not be normalized here).
    mesh_filepath : str
        Path to STL mesh.
    vector_length : float
        Length of the rays (mm). Negative values trace in the opposite
        direction. End point is computed as ``p - L * v`` where ``v`` is the
        provided vector (for historic compatibility).

    Returns
    -------
    intersections : list[list[tuple]]
        For each ray a list of hit points (x,y,z), ordered by distance
        from the ray origin, with coincident hits (same surface point
        reported more than once, e.g. at a shared triangle edge/vertex or
        when the origin lies on the mesh) merged into one.

    Notes
    -----
    Uses vtkStaticCellLocator rather than vtkOBBTree. vtkOBBTree's
    IntersectWithLine silently drops a large share of intersections on
    VTK 9.7.x (measured on a SimNIBS skull mesh: ~27% of skin->skull rays
    reported a hit vs 72% with the other locators, and the count even
    varied from run to run on identical input), and it also misses the
    occasional hit on older versions (cross-checked against trimesh's
    ray casting). Every ray-based metric here (target intersection, skull
    thickness, skin-skull angle, the air-cavity no-go mask, focal-distance
    estimates) goes through this function, so a silent undercount would
    corrupt all of them without any error. The static cell locator gave
    identical, trimesh-consistent results on VTK 9.3.1 through 9.7.1.
    """
    import vtk  # type: ignore

    mesh = load_stl(mesh_filepath)

    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()

    dedup_tol = 1e-3  # mm; far below any real spacing between distinct surfaces

    hits: List[List[Tuple[float, float, float]]] = []
    for i in range(len(points)):
        p0 = points[i]
        p1 = points[i] - vector_length * vectors[i]
        pts = vtk.vtkPoints()
        locator.IntersectWithLine(p0, p1, 1e-6, pts, None)
        dat = pts.GetData()
        n = dat.GetNumberOfTuples()
        raw = [dat.GetTuple3(j) for j in range(n)]
        if n > 1:
            p0a = np.asarray(p0, dtype=float)
            raw.sort(key=lambda h: float(np.linalg.norm(np.asarray(h) - p0a)))
        ray_hits: List[Tuple[float, float, float]] = []
        for h in raw:
            if not ray_hits or np.linalg.norm(np.asarray(h) - np.asarray(ray_hits[-1])) > dedup_tol:
                ray_hits.append(h)
        hits.append(ray_hits)
    return hits


# -----------------------------------------------------------------------------
# High-level helpers
# -----------------------------------------------------------------------------

def create_avoidance_mask(simnibs_mesh_filepath: str,
                          surface_filepath: str,
                          erosion_factor: float) -> np.ndarray:
    """Create a surface mask (0/1) of vertices to avoid for transducer placement.

    Steps (brief)
    -------------
    1) Load ``final_tissues.nii.gz`` → binarize (air cavities are zero)
    2) Fill holes in the binary volume (pure scipy, no Workbench)
    3) Subtract to get an *air-only* mask
    4) Tessellate the air mask to STL via marching cubes
    5) Intersect inward normals from the skin with this mesh → mark vertices
    6) Add safety regions at the eyes and around ears using EEG fiducials
    7) Erode mask on-surface for safety margin

    Returns
    -------
    avoidance_mask : (N,) float
        Per-vertex 0/1 mask for the input ``surface_filepath``.
    """
    import pandas as pd
    from scipy.cluster.vq import kmeans
    from scipy import ndimage
    from simnibs import mesh_io

    out_dir = os.path.split(surface_filepath)[0]
    surf_name = os.path.split(surface_filepath)[1].replace(".surf.gii", "")
    m2m_dir = os.path.split(simnibs_mesh_filepath)[0]

    # ---- 1) binary mask of final tissues
    final_tissues = os.path.join(m2m_dir, "final_tissues.nii.gz")
    bin_path = os.path.join(out_dir, "final_tissues_bin.nii.gz")
    binarize_nifti(final_tissues, bin_path)  # in-place ok

    # ---- 2) fill holes (pure scipy, no Workbench)
    filled_path = os.path.join(out_dir, "final_tissues_bin_filled.nii.gz")
    se_n = ndimage.generate_binary_structure(3, 1)
    img = nib.load(bin_path)
    vol = img.get_fdata()
    if len(vol.shape) == 4:
        vol = vol[:, :, :, 0]
    aff = img.affine
    vol_bool = vol.astype(bool)
    vol_sealed, sealed_faces = _seal_cropped_fov_faces(vol_bool)
    filled = ndimage.binary_fill_holes(vol_sealed, se_n)
    # Cavities open to the exterior in 3-D (sinuses/nasal cavity via the
    # nostrils/airway) are enclosed in axial slices — see _fill_holes_axial.
    filled |= _fill_holes_axial(vol_bool, aff)
    for idx in sealed_faces:
        # Undo the seal in the final result — it's only meant to
        # affect connectivity for hole-detection, not to actually add
        # tissue in that region.
        filled[idx] = vol_bool[idx]
    filled_out = nib.Nifti1Image(filled.astype(np.uint16), aff)
    nib.save(filled_out, filled_path)

    # ---- 3) get air-only mask = filled - bin
    air_path = os.path.join(out_dir, "final_tissues_air.nii.gz")
    subtract_nifti(filled_path, bin_path, air_path)

    # ---- 4) tessellate air mask → STL and GIFTI (for optional smoothing)
    mesh, verts, faces = _marching_cubes_from_binary_volume(air_path, isovalue=0.5)
    air_gii = os.path.join(out_dir, "final_tissues_air.surf.gii")
    air_stl = os.path.join(out_dir, "final_tissues_air.stl")
    _write_gifti_surface(verts, faces, air_gii)
    mesh_io.write_stl(mesh, air_stl)

    # Smoothing via trimesh Laplacian filter (lamb=0.5, 10 iterations —
    # matches the strength/iteration count of the old
    # ``-surface-smoothing`` Workbench call), then re-save the GIFTI/STL
    # in place so downstream steps see the smoothed geometry.
    import trimesh
    air_trimesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    trimesh.smoothing.filter_laplacian(air_trimesh, lamb=0.5, iterations=10)
    _write_gifti_surface(np.asarray(air_trimesh.vertices, dtype=np.float32),
                          np.asarray(air_trimesh.faces, dtype=np.int32),
                          air_gii)
    air_trimesh.export(air_stl)

    # ---- 5) intersect inward normals from skin with air cavities
    skin_coords, skin_normals = compute_surface_metrics(surface_filepath)
    air_hits = compute_vector_mesh_intersections(skin_coords, skin_normals, air_stl, 40)

    avoidance_mask = []
    for hits in air_hits:
        avoidance_mask.append(0 if len(hits) > 0 else 1)
    avoidance_mask = np.asarray(avoidance_mask, dtype=float)

    # ---- 6) eyes region via SimNIBS mesh tags
    convert_simnibs_mesh_to_surfaces(simnibs_mesh_filepath, [1006], "eyes", out_dir)
    eyes_coords, _ = compute_surface_metrics(os.path.join(out_dir, "eyes.surf.gii"))
    eyes_coords = np.asarray(eyes_coords, dtype=float)

    # separate left/right via 1D kmeans on x, then build centers
    x_centers, _ = kmeans(eyes_coords[:, 0], 2)
    left = eyes_coords[eyes_coords[:, 0] < (np.sum(x_centers) / 2)]
    right = eyes_coords[eyes_coords[:, 0] > (np.sum(x_centers) / 2)]
    left_c = np.mean(left, axis=0)
    right_c = np.mean(right, axis=0)

    # 30 mm radius around eye centers
    avoidance_mask[np.linalg.norm((skin_coords - left_c), axis=1) < 30] = 0
    avoidance_mask[np.linalg.norm((skin_coords - right_c), axis=1) < 30] = 0

    # ears via EEG fiducials (LPA/RPA) shifted 15 mm posterior
    eeg_fids = os.path.join(m2m_dir, "eeg_positions", "Fiducials.csv")
    df = pd.read_csv(eeg_fids, header=1)
    LPA = df.iloc[0, 1:4].to_numpy(np.float64)
    RPA = df.iloc[1, 1:4].to_numpy(np.float64)
    LPA[1] -= 15
    RPA[1] -= 15
    avoidance_mask[np.linalg.norm((skin_coords - LPA), axis=1) < 15] = 0
    avoidance_mask[np.linalg.norm((skin_coords - RPA), axis=1) < 15] = 0

    # Everything below halfway between the eyes and the head's own
    # lowest point. Previously: mean_eye_z / 2 — an absolute halving of
    # a coordinate value, which only gives a sensible "somewhere below
    # the eyes" cutoff if Z=0 happens to sit at some fixed anatomical
    # reference (e.g. the base of the neck) — not guaranteed by any
    # NIfTI/mesh coordinate convention. Confirmed on a real dataset
    # where the coordinate origin sits well above the eyes: halving
    # actually pushed the cutoff ABOVE eye-level (since mean_eye_z was
    # negative, halving it made it less negative), excluding 29% of the
    # head including a region above the eyes, rather than the intended
    # "below the eyes" region. This version is guaranteed to never sit
    # above eye-level (0 <= 0.5*(mean_eye_z - head_zmin), since eyes
    # are anatomically above the head's own lowest skin point) and is
    # relative to the head's own geometry rather than an absolute
    # coordinate value with no guaranteed anatomical meaning.
    head_zmin = skin_coords[:, 2].min()
    mean_eye_z = ((left_c + right_c) / 2)[2]
    eye_height_cutoff = mean_eye_z - 0.5 * (mean_eye_z - head_zmin)
    avoidance_mask[skin_coords[:, 2] <= eye_height_cutoff] = 0

    # Save as metric on surface and erode
    create_metric_from_pseudo_nifti("avoidance", avoidance_mask, surface_filepath)
    erode_metric(os.path.join(out_dir, f"avoidance_{surf_name}.func.gii"), surface_filepath, erosion_factor)

    # Reload eroded mask values
    gii = nib.load(os.path.join(out_dir, f"avoidance_{surf_name}.func.gii"))
    avoidance_mask = np.asarray(gii.darrays[0].data)

    # Cleanup intermediates
    for f in glob.glob(os.path.join(out_dir, "final_tissues_air*")):
        try:
            os.remove(f)
        except OSError:
            pass
    for f in glob.glob(os.path.join(out_dir, "eyes*")):
        try:
            os.remove(f)
        except OSError:
            pass

    return avoidance_mask


# -----------------------------------------------------------------------------
# Linear algebra helpers
# -----------------------------------------------------------------------------

def unit_vector(vector: np.ndarray) -> np.ndarray:
    """Return the unit vector of ``vector``."""
    return vector / np.linalg.norm(vector)


def angle_between_vectors(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in radians between vectors ``v1`` and ``v2``."""
    v1_u = unit_vector(v1)
    v2_u = unit_vector(v2)
    return float(np.arccos(np.clip(np.dot(v1_u, v2_u), -1.0, 1.0)))


# -----------------------------------------------------------------------------
# ROI helpers
# -----------------------------------------------------------------------------

def roi_center_of_gravity(roi_filepath: str) -> np.ndarray:
    """Return (x,y,z) center of gravity for a NIfTI ROI.

    Uses Nilearn's center-finder on a probabilistic atlas (works robustly on
    binary masks as well).
    """
    from nilearn import image, plotting

    roi = image.load_img(roi_filepath)
    center = plotting.find_probabilistic_atlas_cut_coords([roi])[0]
    return np.asarray(center)


def vectors_between_surface_and_point(surface_filepath: str, point_coordinates: Sequence[float]) -> np.ndarray:
    """Vector from each surface vertex to a target 3D point.

    Returns
    -------
    (N, 3) ndarray
    """
    coords, _ = compute_surface_metrics(surface_filepath)
    return np.asarray(coords) - np.asarray(point_coordinates)


def distance_between_surface_and_point(surface_filepath: str, point_coordinates: Sequence[float]) -> np.ndarray:
    """Euclidean distance from each surface vertex to a point."""
    vecs = vectors_between_surface_and_point(surface_filepath, point_coordinates)
    return np.linalg.norm(vecs, axis=1)


# -----------------------------------------------------------------------------
# NIfTI → STL (threshold + tessellate)
# -----------------------------------------------------------------------------

def stl_from_nii(nii_filepath: str, threshold: float) -> None:
    """Create a smoothed STL surface named ``*_3Dmodel.stl`` from a NIfTI mask.

    Steps
    -----
    1) Threshold and binarize with NumPy
    2) Marching cubes to get vertices/faces
    3) Write GIFTI and STL; optionally smooth the GIFTI via Workbench
    4) Convert smoothed GIFTI back to STL
    """
    from simnibs import mesh_io

    out_dir, in_name = os.path.split(nii_filepath)
    base = in_name.replace(".nii.gz", "").replace(".nii", "") + "_3Dmodel"

    # 1) threshold & binarize to temporary file
    thr_path = os.path.join(out_dir, base + "_thr.nii.gz")
    bin_path = os.path.join(out_dir, base + "_bin.nii.gz")
    threshold_nifti(nii_filepath, float(threshold), thr_path)
    binarize_nifti(thr_path, bin_path)

    # 2) marching cubes
    mesh, verts, faces = _marching_cubes_from_binary_volume(bin_path)

    # 3) smooth via trimesh Taubin filtering (lamb=0.5, nu=0.5, 10
    #    iterations). Plain Laplacian smoothing (the old
    #    ``-surface-smoothing``-equivalent) causes small/coarsely-
    #    voxelized meshes — like a small subcortical ROI reconstructed
    #    at ~1mm resolution — to drift substantially off-center (up to
    #    ~8mm observed for a ~5.6mm-radius target), since a fixed
    #    iteration count is a disproportionately large amount of
    #    smoothing relative to a small object's own size. Taubin's
    #    alternating shrink/inflate passes cancel that drift almost
    #    entirely (confirmed: 0.00mm centroid shift vs 7.96mm for plain
    #    Laplacian on the same test mesh) while still removing
    #    voxelization/staircase artifacts, and volume is preserved to
    #    within a fraction of a percent.
    import trimesh
    tmesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    trimesh.smoothing.filter_taubin(tmesh, lamb=0.5, nu=0.5, iterations=10)

    gii_path = os.path.join(out_dir, base + ".surf.gii")
    stl_path = os.path.join(out_dir, base + ".stl")
    _write_gifti_surface(np.asarray(tmesh.vertices, dtype=np.float32),
                          np.asarray(tmesh.faces, dtype=np.int32),
                          gii_path)
    tmesh.export(stl_path)


    # cleanup temps
    for p in [thr_path, bin_path]:
        try:
            os.remove(p)
        except OSError:
            pass

    # keep the smoothed *.surf.gii as in the original pipeline


# -----------------------------------------------------------------------------
# Pure-Python replacements for former Workbench functionality
# -----------------------------------------------------------------------------


def mask_metric(metric_filepath: str, mask_filepath: str) -> None:
    """Zero out a metric wherever a mask is <= 0 (in-place).

    Pure nibabel — replaces Workbench's ``-metric-mask``.
    """
    values = np.asarray(nib.load(metric_filepath).darrays[0].data, dtype=np.float32)
    mask = np.asarray(nib.load(mask_filepath).darrays[0].data, dtype=np.float32)
    values = values * (mask > 0)
    _write_functional_gifti(values, metric_filepath)


def threshold_metric(metric_filepath: str, threshold: float) -> None:
    """Create a boolean (x < threshold) copy of a metric.

    Pure nibabel — replaces Workbench's ``-metric-math "x < threshold"``.
    Matches the original semantics exactly: output is 1.0 where the input
    value is below ``threshold``, 0.0 otherwise (not a value clip).
    """
    out_dir, fname = os.path.split(metric_filepath)
    name = fname.replace(".func.gii", "")
    out = os.path.join(out_dir, f"{name}_thresholded.func.gii")

    values = np.asarray(nib.load(metric_filepath).darrays[0].data, dtype=np.float32)
    result = (values < float(threshold)).astype(np.float32)
    _write_functional_gifti(result, out)


_STRUCTURE_LABEL_MAP = {
    # Maps the underscore-caps CLI-style labels used throughout this
    # codebase to the CamelCase strings Workbench actually writes into
    # GIFTI "AnatomicalStructurePrimary" metadata.
    "CORTEX_LEFT": "CortexLeft",
    "CORTEX_RIGHT": "CortexRight",
    "CEREBELLUM": "Cerebellum",
    "OTHER": "Other",
}


def add_structure_information(filepath: str, structure_label: str) -> None:
    """Annotate a surface or metric GIFTI with a structure label.

    Pure nibabel — replaces Workbench's ``-set-structure``. Sets the
    standard GIFTI "AnatomicalStructurePrimary" (and, for surfaces,
    "GeometricType") metadata *both* at the file level and on every
    individual DataArray. Workbench reads the per-DataArray metadata to
    determine a surface's Structure/Orientation — file-level metadata
    alone leaves it unable to identify the surface, which shows up as
    "Unknown" orientation and an empty surface view.
    """
    gii = nib.load(filepath)
    structure = _STRUCTURE_LABEL_MAP.get(structure_label, structure_label)
    is_surface = filepath.endswith(".surf.gii")

    gii.meta['AnatomicalStructurePrimary'] = structure
    if is_surface:
        gii.meta['GeometricType'] = 'Reconstruction'

    for da in gii.darrays:
        da.meta['AnatomicalStructurePrimary'] = structure
        if is_surface:
            da.meta['GeometricType'] = 'Reconstruction'

    nib.save(gii, filepath)

# -----------------------------------------------------------------------------
# Localite / Brainsight / BabelBrain / k-Plan utilities
# -----------------------------------------------------------------------------

# Small fixed rotation added whenever a roll of exactly 0/180/360
# degrees would otherwise be used — see deterministic_perpendicular_frame.
_ROLL_SAFETY_NUDGE_DEGREES = 1.0

def deterministic_perpendicular_frame(primary_axis: Sequence[float],
                                      roll_degrees: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    """Build two vectors perpendicular to `primary_axis`, deterministically
    (previously this was a random choice — see create_Localite_position_matrix
    / create_SimNIBS_position_matrix), with `roll_degrees` controlling
    rotation around `primary_axis`.

    At roll_degrees=0, the first returned vector is
    normalize(cross(reference, primary_axis)), where `reference` is a
    fixed, non-axis-aligned vector (unless that's nearly parallel to
    primary_axis, in which case a second fixed non-axis-aligned
    fallback is used instead).

    `reference` is deliberately NOT a coordinate axis like (0,0,1): the
    cross product of any vector with an axis-aligned reference is
    always exactly perpendicular to that axis too, which forces one
    component of the result to be an exact 0.0 at roll_degrees=0 (and
    180) for essentially any primary_axis — confirmed (via a stress
    test across thousands of random directions) to disappear entirely
    once the reference isn't axis-aligned. This was a real, reproducible
    bug: BabelBrain failed to load exported trajectories at the default
    roll of 0 degrees because of exactly this exact-zero matrix entry —
    a new failure mode versus the old np.random.randn(3)-based roll
    choice, which essentially never produced an exact zero.

    On top of that: even after the above fix, roll_degrees values of
    exactly 0, 180, or 360 are nudged by a small fixed offset
    (_ROLL_SAFETY_NUDGE_DEGREES) before building the frame — a
    defensive belt-and-suspenders measure requested after a report
    that 0-degree roll was still producing a faulty BabelBrain
    trajectory. The nudge is applied here, centrally, so it
    automatically covers both the actual generated position matrices
    AND Viewer.py's live preview (which calls this same function) —
    the preview's roll slider/label are driven by the user's own
    selected value and are unaffected, so the UI still reads "0 degrees"
    even though the underlying geometry uses a tiny nonzero rotation.

    Returns
    -------
    (perp_a, perp_b) : unit vectors, both perpendicular to primary_axis
        and to each other, with cross(primary_axis, perp_a) == perp_b.
    """
    import math

    if roll_degrees % 180.0 == 0.0:
        roll_degrees = roll_degrees + _ROLL_SAFETY_NUDGE_DEGREES

    primary = unit_vector(np.asarray(primary_axis, dtype=float))
    reference = unit_vector(np.array([1.0, 1.0, 1.0]))
    if abs(np.dot(reference, primary)) > 0.95:
        reference = unit_vector(np.array([1.0, -1.0, 1.0]))
    base_a = unit_vector(np.cross(reference, primary))
    base_b = np.cross(primary, base_a)  # already unit length (primary, base_a orthonormal)

    theta = math.radians(roll_degrees)
    perp_a = math.cos(theta) * base_a + math.sin(theta) * base_b
    perp_b = np.cross(primary, perp_a)
    return perp_a, perp_b


def create_SimNIBS_position_matrix(center_coordinates: Sequence[float], z_vector: Sequence[float],
                                   roll_degrees: float = 0.0) -> np.ndarray:
    """Build a 4×4 SimNIBS-style pose matrix from a center and a z-axis.

    The x/y axes are perpendicular to z, deterministic, and rotatable via
    roll_degrees (see deterministic_perpendicular_frame) — previously
    chosen randomly.
    """
    center = np.asarray(center_coordinates, dtype=float)
    z = unit_vector(np.asarray(z_vector, dtype=float))

    M = np.zeros((4, 4), dtype=float)
    M[3, 3] = 1.0
    M[:3, 3] = center
    M[:3, 2] = z

    y, x = deterministic_perpendicular_frame(z, roll_degrees)
    M[:3, 1] = y
    M[:3, 0] = x
    return M


def create_Localite_position_matrix(center_coordinates: Sequence[float], x_vector: Sequence[float],
                                    roll_degrees: float = 0.0) -> np.ndarray:
    """Build a 4×4 Localite-style pose matrix from a center and an x-axis.

    The y/z axes are perpendicular to x, deterministic, and rotatable via
    roll_degrees (see deterministic_perpendicular_frame) — previously
    chosen randomly.
    """
    center = np.asarray(center_coordinates, dtype=float)
    x = unit_vector(np.asarray(x_vector, dtype=float))

    M = np.zeros((4, 4), dtype=float)
    M[3, 3] = 1.0
    M[:3, 3] = center
    M[:3, 0] = x

    y, z = deterministic_perpendicular_frame(x, roll_degrees)
    M[:3, 1] = y
    M[:3, 2] = z
    return M


def create_fake_XML_structure_for_Localite(Localite_position_matrix: np.ndarray,
                                           position_name: str,
                                           element_index: int,
                                           uid: int) -> str:
    """Return an XML snippet for a Localite InstrumentMarker."""
    M = Localite_position_matrix
    def f(v: float) -> str:
        return str(round(float(v), 6))
    xml = (
        f'    <Element index="{element_index}" selected="true" type="InstrumentMarker">\n'
        f'            <InstrumentMarker additionalInformation="" alwaysVisible="false"\n'
        f'                color="#00ff00" description="{position_name}" locked="false" set="true" uid="{uid}">\n'
        f'                <Matrix4D data00="{f(M[0,0])}" data01="{f(M[0,1])}" data02="{f(M[0,2])}"\n'
        f'                    data03="{f(M[0,3])}" data10="{f(M[1,0])}" data11="{f(M[1,1])}"\n'
        f'                    data12="{f(M[1,2])}" data13="{f(M[1,3])}" data20="{f(M[2,0])}"\n'
        f'                    data21="{f(M[2,1])}" data22="{f(M[2,2])}" data23="{f(M[2,3])}" data30="0.0"\n'
        f'                    data31="0.0" data32="0.0" data33="1.0"/>\n'
        f'            </InstrumentMarker>\n'
        f'        </Element>\n'
    )
    return xml


def export_Brainsight_trajectory(SimNIBS_position_matrix: np.ndarray,
                                 output_filepath: str):
    """Export trajectory text file for Brainsight."""

    simnibs.brainsight().write(np.squeeze(SimNIBS_position_matrix), output_filepath, overwrite=True)


def export_BabelBrain_trajectory(SimNIBS_position_matrix: np.ndarray,
                                 anchor_coordinates: Sequence[float],
                                 output_filepath: str,
                                 roi_name: str = "PlanTUS transducer position"):
    """Export trajectory text file for BabelBrain.

    anchor_coordinates is the point BabelBrain's trajectory format
    anchors the placement at — the target ROI's center of gravity when
    the beam axis is aimed exactly there ("target_centered" mode), or
    a point actually on the trajectory line otherwise (see
    prepare_acoustic_simulation's "vertex_normal" mode) — anchoring at
    the target center while the axis points elsewhere would describe
    two different lines, which BabelBrain has no way to reconcile.

    roi_name labels the exported trajectory/placement — target ROI
    name + vertex number by default, from the caller — falls back to
    a generic label if not given.
    """

    BabelBrain_position_matrix = SimNIBS_position_matrix.copy()
    BabelBrain_position_matrix[0:3,3] = anchor_coordinates

    simnibs.brainsight().write(np.squeeze(BabelBrain_position_matrix), output_filepath, overwrite=True)

    with open(output_filepath, 'r') as file:
      filedata = file.read()
    filedata = filedata.replace('NIfTI:Aligned', 'Brainsight')
    filedata = filedata.replace('SimNIBS v4.5.0', 'PlanTUS')
    filedata = filedata.replace('# Units: millimetres, degrees, milliseconds, and microvolts',
                                '# X=right->left, Y=anterior->posterior, Z=inferior->superior\n# Units: millimetres, degrees, milliseconds, and microvolts')
    # Was a blind filedata.replace('000', ...) — corrupted any numeric
    # value containing that digit sequence anywhere (confirmed: matched
    # inside "0.0000", "1000.5", "100.000", etc.), not just the intended
    # placeholder token. Matches only a standalone "000" (not adjacent
    # to a digit or decimal point on either side) instead — verified
    # against representative matrix-value strings before shipping.
    filedata = re.sub(r'(?<![\d.])000(?![\d.])', roi_name, filedata)
    with open(output_filepath, 'w') as file:
      file.write(filedata)


def convert_Localite_to_kPlan_position_matrix(Localite_position_matrix: np.ndarray) -> np.ndarray:
    """Convert Localite 4×4 matrix to k-Plan coordinates.

    Also converts translation from mm (Localite) to meters (k-Plan).
    """
    M = Localite_position_matrix.copy()
    K = M.copy()
    K[:3, 0] = -M[:3, 1]
    K[:3, 1] = M[:3, 2]
    K[:3, 2] = -M[:3, 0]
    K[:3, 3] = K[:3, 3] / 1000.0
    return K


def transform_surface_model(surface_model_filepath: str,
                            transform_filepath: str,
                            output_filepath: str,
                            structure: str) -> None:
    """Apply a 4×4 affine to a GIFTI surface model.

    Pure nibabel/NumPy — replaces Workbench's ``-surface-apply-affine``.
    Faces are untouched; only vertex coordinates are transformed
    (row-vector convention: v' = v @ A[:3,:3].T + A[:3,3], i.e. the same
    convention Workbench and nibabel affines use).
    """
    vertices, faces, _ = _load_gifti_mesh(surface_model_filepath)
    A = np.loadtxt(transform_filepath)  # plain-text 4x4 matrix, as written by np.savetxt elsewhere

    vertices_h = np.hstack([vertices, np.ones((vertices.shape[0], 1))])
    vertices_out = (vertices_h @ A.T)[:, :3]

    _write_gifti_surface(vertices_out.astype(np.float32), faces.astype(np.int32), output_filepath)
    add_structure_information(output_filepath, structure)


def create_kps_file_for_kPlan(position_matrix_filepath: str, kps_filename: str) -> None:
    """Create a *.kps file (HDF5) for k-Plan from a MATLAB .mat pose matrix."""
    import numpy as np
    import scipy
    import h5py

    if np.lib.NumpyVersion(np.__version__) < '2.0.0':
        strfunc = np.string_
    else:
        strfunc = np.bytes_

    out_dir, _ = os.path.split(position_matrix_filepath)
    out_file = os.path.join(out_dir, f"{kps_filename}.kps")

    mat = scipy.io.loadmat(position_matrix_filepath)
    M = mat["position_matrix"].T.reshape((1, 4, 4)).astype("float32")

    with h5py.File(out_file, "w") as f:
        dset = f.create_dataset("/1/position_transform", (1, 4, 4), dtype="float32")
        dset[:] = M
        f["/1"].attrs.create("transform_label", strfunc("Localite transducer position"))
        f.attrs.create("application_name", strfunc("k-Plan"))
        f.attrs.create("file_type", strfunc("k-Plan Transducer Position"))
        f.attrs.create("number_transforms", np.array([1], dtype=np.uint64))


# -----------------------------------------------------------------------------
# Focus/ellipsoid/transducer geometry writers
# -----------------------------------------------------------------------------

def create_surface_ellipsoid(length: float, width: float,
                             position_transform_filepath: str,
                             reference_volume_filepath: str,
                             output_filepath: str) -> None:
    """Write an ellipsoidal surface (*.surf.gii) and apply an affine.

    """
    from nibabel.gifti import GiftiImage, GiftiDataArray

    out_dir, _ = os.path.split(output_filepath)

    ref = nib.load(reference_volume_filepath)
    shape = ref.shape[:3]
    pixdim = ref.header["pixdim"][1:4]

    # radii in mm
    a = float(shape[0]) * float(pixdim[0]) * (float(width) / (float(shape[0]) * float(pixdim[0]))) / 2
    b = float(shape[1]) * float(pixdim[1]) * (float(width) / (float(shape[0]) * float(pixdim[0]))) / 2
    c = float(shape[2]) * float(pixdim[2]) * (float(length) / (float(shape[2]) * float(pixdim[2]))) / 2

    phi = np.linspace(0, 2 * np.pi, 50)
    theta = np.linspace(0, np.pi, 50)
    phi, theta = np.meshgrid(phi, theta)

    x = a * np.sin(theta) * np.cos(phi)
    y = b * np.sin(theta) * np.sin(phi)
    z = c * np.cos(theta)

    points = np.vstack((x.flatten(), y.flatten(), z.flatten())).T.astype(np.float32)
    faces = []
    nr, nc = x.shape
    for i in range(nr - 1):
        for j in range(nc - 1):
            faces.append([i * nc + j, i * nc + (j + 1), (i + 1) * nc + j])
            faces.append([(i + 1) * nc + j, i * nc + (j + 1), (i + 1) * nc + (j + 1)])
    faces = np.array(faces, dtype=np.int32)

    gii = GiftiImage(darrays=[
        GiftiDataArray(data=points, intent="NIFTI_INTENT_POINTSET"),
        GiftiDataArray(data=faces, intent="NIFTI_INTENT_TRIANGLE"),
    ])
    tmp = os.path.join(out_dir, "ellipsoid_tmp.surf.gii")
    nib.save(gii, tmp)

    # apply transform + set structure
    transform_surface_model(tmp, position_transform_filepath, output_filepath, "CORTEX_RIGHT")
    try:
        os.remove(tmp)
    except OSError:
        pass


def create_volume_ellipsoid(length: float, width: float,
                             position_transform_filepath: str,
                             reference_volume_filepath: str,
                             output_filepath: str) -> None:
    """Alias to :func:`create_surface_ellipsoid` (API compatibility)."""
    create_surface_ellipsoid(length, width, position_transform_filepath, reference_volume_filepath, output_filepath)


def voxelize_ellipsoid_in_volume(length: float, width: float,
                                 position_transform_filepath: str,
                                 reference_volume_filepath: str,
                                 output_filepath: str) -> None:
    """Rasterize a solid ellipsoid directly into a binary NIfTI volume.

    Pure NumPy/nibabel — replaces the old Workbench pipeline of
    ``-surface-coordinates-to-metric`` + ``-metric-to-volume-mapping
    -ribbon-constrained`` (using a second, slightly smaller ellipsoid
    surface only to define a thin "ribbon" as a rasterization proxy) +
    ``-volume-fill-holes``. Since the ellipsoid's exact geometry (radii
    + placement transform) is already known — it's the same definition
    used by :func:`create_surface_ellipsoid` — we can just evaluate the
    ellipsoid equation at every voxel center directly. No inner surface,
    no ribbon, no hole-filling needed; this is exact rather than a
    surface-shell approximation, up to ordinary voxel discretization.

    Uses the same (a, b, c) radii formula as :func:`create_surface_ellipsoid`,
    including its quirk where ``b`` scales with the reference volume's
    x/y field-of-view ratio rather than always equalling ``width/2``
    (it only reduces to ``width/2`` when the volume's x and y extents
    match, e.g. a typical isotropic 256^3 SimNIBS T1). Kept identical
    on purpose for behavioral parity with the surface-based ellipsoid.

    Parameters
    ----------
    length, width : float
        Same meaning as in :func:`create_surface_ellipsoid` (mm).
    position_transform_filepath : str
        Path to a plain-text 4x4 affine (ellipsoid-local -> world mm),
        as written by ``np.savetxt`` elsewhere in this module.
    reference_volume_filepath : str
        Defines the output grid (shape, affine) — typically the T1.
    output_filepath : str
        Destination ``.nii.gz`` for the binary (0/1) ellipsoid mask.
    """
    ref = nib.load(reference_volume_filepath)
    shape = ref.shape[:3]
    pixdim = ref.header["pixdim"][1:4]
    affine = ref.affine

    a = float(shape[0]) * float(pixdim[0]) * (float(width) / (float(shape[0]) * float(pixdim[0]))) / 2
    b = float(shape[1]) * float(pixdim[1]) * (float(width) / (float(shape[0]) * float(pixdim[0]))) / 2
    c = float(shape[2]) * float(pixdim[2]) * (float(length) / (float(shape[2]) * float(pixdim[2]))) / 2

    A = np.loadtxt(position_transform_filepath)
    A_inv = np.linalg.inv(A)

    ijk = np.indices(shape).reshape(3, -1).T
    ijk_h = np.hstack([ijk, np.ones((ijk.shape[0], 1))])
    world_h = ijk_h @ affine.T
    local_h = world_h @ A_inv.T
    x, y, z = local_h[:, 0], local_h[:, 1], local_h[:, 2]

    inside = (x / a) ** 2 + (y / b) ** 2 + (z / c) ** 2 <= 1.0
    mask = inside.reshape(shape).astype(np.uint8)

    nib.save(nib.Nifti1Image(mask, affine), output_filepath)


def create_surface_transducer_model(radius: float, height: float, output_filepath: str) -> None:
    """Create a simple cylindrical transducer surface (*.surf.gii)."""
    from nibabel.gifti import GiftiImage, GiftiDataArray

    out_dir, _ = os.path.split(output_filepath)
    num = 100
    theta = np.linspace(0, 2 * np.pi, num)
    x = radius * np.cos(theta)
    y = radius * np.sin(theta)
    z = np.zeros_like(x)

    bottom = np.vstack((x, y, z)).T.astype(np.float32)
    top = np.vstack((x, y, z + height)).T.astype(np.float32)
    points = np.vstack((bottom, top))

    faces = []
    for i in range(num - 1):
        faces.append([i, i + 1, num + i])
        faces.append([i + 1, num + i + 1, num + i])
    faces.append([num - 1, 0, 2 * num - 1])
    faces.append([0, num, 2 * num - 1])
    for i in range(1, num - 1):
        faces.append([0, i, i + 1])
        faces.append([num, num + i, num + i + 1])
    faces = np.array(faces, dtype=np.int32)

    gii = GiftiImage(darrays=[
        GiftiDataArray(data=points, intent='NIFTI_INTENT_POINTSET'),
        GiftiDataArray(data=faces, intent='NIFTI_INTENT_TRIANGLE'),
    ])
    nib.save(gii, os.path.join(out_dir, "transducer_tmp.surf.gii"))
    shutil.move(os.path.join(out_dir, "transducer_tmp.surf.gii"), output_filepath)


# -----------------------------------------------------------------------------
# k-Plan result export & planning helpers (extended from original file)
# -----------------------------------------------------------------------------

def compute_FLHM_for_focal_distance(focal_distance: float,
                                    focal_distance_list: Sequence[float],
                                    flhm_list: Sequence[float]) -> float:
    """Compute expected FLHM from a calibration curve (cubic fit).

    ``focal_distance`` may also be an array, in which case an array of
    FLHM values is returned (one fit for all of them).
    """
    if len(focal_distance_list) == 1 or len(flhm_list) == 1: # in the case of single-element transducers

        FLHM = np.full(np.shape(focal_distance), float(flhm_list[0]))

    else: # in the case of steerable transducers
        import pandas as pd
        from scipy.optimize import curve_fit

        df = pd.DataFrame({'Focal Distance': focal_distance_list, 'FLHM': flhm_list})

        def cubic(x, a, b, c, d):
            return a + b * x + c * (x ** 2) + d * (x ** 3)

        pars, _ = curve_fit(f=cubic,
                            xdata=df["Focal Distance"],
                            ydata=df["FLHM"],
                            p0=[0, 0, 0, 0],
                            bounds=[-np.inf, np.inf])

        focal_distance = np.asarray(focal_distance, dtype=float)
        FLHM = pars[0] + pars[1] * focal_distance + pars[2] * focal_distance ** 2 + pars[3] * focal_distance ** 3

    return float(FLHM) if np.ndim(FLHM) == 0 else np.asarray(FLHM, dtype=float)


def kPlan_results_to_nifti(h5_filepath: str, CT_filepath: str) -> None:
    """Convert k-Plan HDF5 outputs (mask, pressure, thermal) into T1/pCT space NIfTI."""
    import h5py
    import ants

    h5_path = os.path.split(h5_filepath)[0]
    h5_name = os.path.split(h5_filepath)[1].replace('.h5', '')

    with h5py.File(h5_filepath, 'r') as results:
        medium_mask = results["medium_properties/medium_mask"][:]
        medium_mask_grid_spacing = results["medium_properties/medium_mask"].attrs["grid_spacing"]
        sonications = results["sonications"]

        def get_affine(diagonal_element: float) -> np.ndarray:
            A = np.zeros((4, 4), dtype=float)
            A[0, 0] = diagonal_element
            A[1, 1] = diagonal_element
            A[2, 2] = diagonal_element
            A[3, 3] = 1.0
            return A

        affine = get_affine(float(medium_mask_grid_spacing[0]) * 1000.0)

        # convert base mask once
        medium_mask_image = nib.Nifti1Image(np.transpose(medium_mask), affine=affine)

        for i in range(len(sonications)):
            pa = results[f"sonications/{i+1}/simulated_field/pressure_amplitude"][:]
            td = results[f"sonications/{i+1}/simulated_field/thermal_dose"][:]

            pressure_amplitude_image = nib.Nifti1Image(np.transpose(pa), affine=affine)
            thermal_dose_image = nib.Nifti1Image(np.transpose(td), affine=affine)

            # ANTs: register medium_mask to CT, then apply to all
            CT_ants = ants.image_read(CT_filepath)
            mm_ants = ants.from_nibabel(medium_mask_image)
            pa_ants = ants.from_nibabel(pressure_amplitude_image)
            td_ants = ants.from_nibabel(thermal_dose_image)

            reg = ants.registration(fixed=CT_ants,
                                    moving=mm_ants,
                                    type_of_transform='TRSAA',
                                    reg_iterations=[100, 3, 4, 5, 6])

            mm_tx = ants.apply_transforms(fixed=CT_ants, moving=mm_ants,
                                          transformlist=reg['fwdtransforms'],
                                          interpolator='linear')
            pa_tx = ants.apply_transforms(fixed=CT_ants, moving=pa_ants,
                                          transformlist=reg['fwdtransforms'],
                                          interpolator='linear')
            td_tx = ants.apply_transforms(fixed=CT_ants, moving=td_ants,
                                          transformlist=reg['fwdtransforms'],
                                          interpolator='linear')

            nib.save(ants.to_nibabel(mm_tx), os.path.join(h5_path, f"{h5_name}_MediumMask_Sonication{i+1}.nii.gz"))
            nib.save(ants.to_nibabel(pa_tx), os.path.join(h5_path, f"{h5_name}_AcousticPressure_Sonication{i+1}.nii.gz"))
            nib.save(ants.to_nibabel(td_tx), os.path.join(h5_path, f"{h5_name}_ThermalDose_Sonication{i+1}.nii.gz"))



# -----------------------------------------------------------------------------
# Avoidance (control-region) planning helpers
# -----------------------------------------------------------------------------
#
# Used by the wrapper (per-vertex candidate maps), the viewer (live
# preview of the picked placement) and prepare_acoustic_simulation()
# (final accept/reject), so all three apply the same rules:
#   - the focus sits at `focus_depth_fraction` along the longest segment
#     where the beam axis crosses the target ROI (0 = near edge,
#     0.5 = middle, 1 = far edge);
#   - the focal distance must be reachable (or is clamped, if enabled);
#   - the focus ellipsoid must overlap the target by at least
#     `min_target_overlap_fraction` and the avoid ROI by at most
#     `max_avoid_overlap_fraction` of its volume;
#   - avoid_mode "proximal" also rejects beams that cross the avoid ROI
#     before reaching the focus; "path" rejects beams that cross it at all.

AVOID_MODES = ("focus", "proximal", "path")


class PlacementRejected(Exception):
    """Raised by prepare_acoustic_simulation() when a placement fails the
    avoidance/focus rules. The message is the human-readable reason;
    nothing is written to disk for a rejected placement."""


def compute_binary_volume_overlap(volume_a_filepath: str,
                                  volume_b_filepath: str,
                                  threshold: float = 0.5) -> dict:
    """Voxel-wise overlap between two binary NIfTI volumes.

    ``volume_b`` is resampled onto ``volume_a``'s grid (nearest-neighbour)
    if the two grids differ. Both volumes are binarized at ``threshold``.

    Returns
    -------
    dict with keys intersection_voxels, a_voxels, b_voxels, union_voxels
    (int) and dice (float, 0 if both empty).
    """
    from nilearn import image

    img_a = image.load_img(volume_a_filepath)
    img_b = image.load_img(volume_b_filepath)

    a = np.asarray(img_a.get_fdata())
    while a.ndim > 3:
        a = a[..., 0]
    a_bin = (a > threshold)

    same_grid = (img_b.shape[:3] == img_a.shape[:3]) and np.allclose(img_a.affine, img_b.affine)
    if not same_grid:
        img_b = image.resample_to_img(img_b, img_a, interpolation="nearest")

    b = np.asarray(img_b.get_fdata())
    while b.ndim > 3:
        b = b[..., 0]
    b_bin = (b > threshold)

    inter = int(np.count_nonzero(a_bin & b_bin))
    a_n = int(np.count_nonzero(a_bin))
    b_n = int(np.count_nonzero(b_bin))
    union = int(np.count_nonzero(a_bin | b_bin))
    dice = (2.0 * inter / (a_n + b_n)) if (a_n + b_n) > 0 else 0.0

    return {
        "intersection_voxels": inter,
        "a_voxels": a_n,
        "b_voxels": b_n,
        "union_voxels": union,
        "dice": dice,
    }


def target_segments_from_hits(hits) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Pair ordered ray/mesh hits into (entry, exit) segments: 0-1, 2-3, ...

    A trailing unpaired hit (ray ends inside the mesh, or grazes it) is
    ignored, as is a single hit.
    """
    hits_arr = np.asarray(hits, dtype=float).reshape(-1, 3)
    return [(hits_arr[j], hits_arr[j + 1]) for j in range(0, len(hits_arr) - 1, 2)]


def focus_point_from_hits(hits, focus_depth_fraction: float = 0.5) -> Optional[np.ndarray]:
    """Point at ``focus_depth_fraction`` along the longest target segment
    (0 = proximal/near edge, 0.5 = midpoint, 1 = distal edge), or None
    if the ray doesn't cross the target."""
    segments = target_segments_from_hits(hits)
    if not segments:
        return None
    lengths = [np.linalg.norm(p_exit - p_entry) for p_entry, p_exit in segments]
    p_entry, p_exit = segments[int(np.argmax(lengths))]
    frac = float(np.clip(focus_depth_fraction, 0.0, 1.0))
    return p_entry + frac * (p_exit - p_entry)


def summarize_target_hits(skin_coords: np.ndarray,
                          skin_target_hits,
                          focus_depth_fraction: float = 0.5):
    """Per-vertex summary of skin-normal rays cast into a target mesh.

    Returns
    -------
    target_hit_length : (N,) float
        Total length (mm) of target crossed by the ray (sum over segments).
    target_hit_distance : (N,) float
        Distance from the skin vertex to the focus point (NaN if no hit).
    focus_points : (N, 3) float
        Focus point per vertex — see focus_point_from_hits() (NaN if no hit).
    """
    n = len(skin_coords)
    target_hit_length = np.zeros(n, dtype=float)
    target_hit_distance = np.full(n, np.nan, dtype=float)
    focus_points = np.full((n, 3), np.nan, dtype=float)

    for i, hits in enumerate(skin_target_hits):
        segments = target_segments_from_hits(hits)
        if not segments:
            continue
        target_hit_length[i] = float(sum(np.linalg.norm(b - a) for a, b in segments))
        focus = focus_point_from_hits(hits, focus_depth_fraction)
        focus_points[i] = focus
        target_hit_distance[i] = float(np.linalg.norm(focus - skin_coords[i]))

    return target_hit_length, target_hit_distance, focus_points


def ray_intersection_lengths(hits_per_ray) -> np.ndarray:
    """Total length (mm) of mesh crossed per ray (sum over paired segments)."""
    return np.asarray([
        float(sum(np.linalg.norm(b - a) for a, b in target_segments_from_hits(h)))
        for h in hits_per_ray
    ])


def focus_along_beam(skin_point: Sequence[float],
                     beam_direction: Sequence[float],
                     target_stl_filepath: str,
                     focus_depth_fraction: float = 0.5,
                     ray_length: float = 200) -> Optional[np.ndarray]:
    """Focus point for a beam entering at ``skin_point`` along the inward
    ``beam_direction``: the point at ``focus_depth_fraction`` along the
    longest segment where the beam crosses the target mesh (None if it
    doesn't). compute_vector_mesh_intersections traces p - L*v, hence
    the negated direction."""
    p = np.asarray(skin_point, dtype=float)
    d = unit_vector(np.asarray(beam_direction, dtype=float))
    hits = compute_vector_mesh_intersections([p], [-d], target_stl_filepath, ray_length)[0]
    return focus_point_from_hits(hits, focus_depth_fraction)


def first_avoid_depth_along_beam(skin_point: Sequence[float],
                                 beam_direction: Sequence[float],
                                 avoid_stl_filepath: str,
                                 ray_length: float = 200) -> Optional[float]:
    """Depth (mm from the skin, along the beam) of the first point where
    the beam enters the avoid mesh, or None if it never crosses it."""
    p = np.asarray(skin_point, dtype=float)
    d = unit_vector(np.asarray(beam_direction, dtype=float))
    hits = compute_vector_mesh_intersections([p], [-d], avoid_stl_filepath, ray_length)[0]
    segments = target_segments_from_hits(hits)
    if not segments:
        return None
    return float(np.dot(segments[0][0] - p, d))


def resolve_focal_distance(raw_focal_distance: float,
                           min_distance: float,
                           max_distance: float,
                           clamp_focal_distance: bool) -> Tuple[Optional[float], Optional[str]]:
    """Apply the focal-depth range rule.

    Returns (focal_distance, None) if usable (clamped into range when
    ``clamp_focal_distance``), or (None, reason) if it must be rejected.
    """
    if min_distance <= raw_focal_distance <= max_distance:
        return raw_focal_distance, None
    if clamp_focal_distance:
        return float(np.clip(raw_focal_distance, min_distance, max_distance)), None
    direction = "smaller" if raw_focal_distance > max_distance else "larger"
    return None, (f"focal distance {raw_focal_distance:.1f} mm is outside the transducer's range "
                  f"[{min_distance}, {max_distance}] mm (try a {direction} focus_depth_fraction, "
                  f"or set clamp_focal_distance: true)")


def focus_overlap_verdict(target_fraction: float,
                          avoid_fraction: Optional[float],
                          min_target_overlap_fraction: float,
                          max_avoid_overlap_fraction: float) -> Optional[str]:
    """Rejection reason for a focus with the given overlap fractions (of
    the focus volume), or None if it passes. ``avoid_fraction`` is None
    when there is no avoid ROI."""
    if target_fraction <= 0 or target_fraction < min_target_overlap_fraction:
        return (f"focus overlaps the target only {100 * target_fraction:.1f}% "
                f"(at least {100 * min_target_overlap_fraction:.1f}% required, and some overlap is always required)")
    if avoid_fraction is not None and avoid_fraction > max_avoid_overlap_fraction:
        return (f"focus overlaps the avoid ROI {100 * avoid_fraction:.1f}% "
                f"(at most {100 * max_avoid_overlap_fraction:.1f}% allowed)")
    return None


def _focus_ellipsoid_radii(length: float, width: float, reference_volume_filepath: str) -> Tuple[float, float, float]:
    """(a, b, c) radii (mm) of the focus ellipsoid — the same formula as
    create_surface_ellipsoid() / voxelize_ellipsoid_in_volume()."""
    ref = nib.load(reference_volume_filepath)
    shape = ref.shape[:3]
    pixdim = ref.header["pixdim"][1:4]
    a = float(width) / 2
    b = float(shape[1]) * float(pixdim[1]) * (float(width) / (float(shape[0]) * float(pixdim[0]))) / 2
    c = float(length) / 2
    return a, b, c


def binarize_roi_mask(in_path: str, out_path: str, threshold: float) -> Tuple[int, int]:
    """Write a 0/1 copy of an ROI mask, keeping voxels >= ``threshold``.

    ``threshold`` is a fraction in (0, 1]. Probability maps stored as
    percentages (maximum > 1, e.g. Harvard-Oxford's 0-100 maps) are
    handled by scaling the threshold by 100, so 0.5 means 50% in both
    cases. An already-binary mask is unchanged for any threshold in (0, 1].

    Returns (non-zero voxels in the input, voxels kept).
    """
    img = nib.load(in_path)
    data = np.asarray(img.get_fdata())
    scale = 100.0 if np.nanmax(data) > 1.0 else 1.0
    mask = (data >= float(threshold) * scale).astype(np.uint8)
    out = nib.Nifti1Image(mask, img.affine, img.header)
    out.set_data_dtype(np.uint8)
    out.header.set_slope_inter(1.0, 0.0)  # drop any intensity scaling of the source map
    nib.save(out, out_path)
    return int(np.count_nonzero(data > 0)), int(np.count_nonzero(mask))


def load_roi_masks(roi_filepaths: Sequence[str]) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Load NIfTI masks as (boolean array, inverse affine) pairs for
    estimate_focus_roi_fractions()."""
    rois = []
    for path in roi_filepaths:
        img = nib.load(path)
        data = np.asarray(img.dataobj)
        while data.ndim > 3:
            data = data[..., 0]
        rois.append((data > 0.5, np.linalg.inv(img.affine)))
    return rois


def estimate_focus_roi_fractions(focus_centers: np.ndarray,
                                 beam_directions: np.ndarray,
                                 focus_lengths: np.ndarray,
                                 focus_width: float,
                                 reference_volume_filepath: str,
                                 roi_masks: Sequence,
                                 samples_per_axis: int = 9,
                                 chunk_size: int = 2000) -> np.ndarray:
    """Approximate fraction of each focus ellipsoid's volume inside each ROI.

    Fast stand-in for voxelizing every candidate focus and running
    compute_binary_volume_overlap() on it (what prepare_acoustic_simulation
    does for the one placement that is actually generated): the ellipsoid
    is sampled on a regular grid of points (``samples_per_axis``^3 grid,
    restricted to the unit ball, ~380 points by default) and each point is
    looked up in the ROI masks. Close to, but not bit-identical with, the
    exact voxel count — fine for maps and live previews; the final
    placement is always checked exactly.

    Parameters
    ----------
    focus_centers : (N, 3) world coordinates (mm) of the focus centers.
    beam_directions : (N, 3) beam axis per focus (the ellipsoid's long axis).
    focus_lengths : (N,) or scalar FLHM (mm) per focus.
    focus_width : float, focus width (mm) — 5 throughout PlanTUS.
    reference_volume_filepath : T1 path (sets the radii exactly as
        _focus_ellipsoid_radii does).
    roi_masks : NIfTI mask paths (> 0.5 is inside), or the output of
        load_roi_masks() to avoid re-reading them on repeated calls.

    Returns
    -------
    (N, len(roi_masks)) float — NaN where the focus center is NaN.
    """
    n_foci = len(np.asarray(focus_centers, dtype=float).reshape(-1, 3))
    out = np.full((n_foci, len(roi_masks)), np.nan, dtype=float)
    rois = [load_roi_masks([m])[0] if isinstance(m, str) else m for m in roi_masks]

    for idx, flat in _iter_focus_sample_points(focus_centers, beam_directions, focus_lengths, focus_width,
                                               reference_volume_filepath, samples_per_axis, chunk_size):
        for r, (mask, inv_affine) in enumerate(rois):
            values = _lookup_volume(mask, inv_affine, flat, outside=False)
            out[idx, r] = values.reshape(len(idx), -1).mean(axis=1)

    return out


def _iter_focus_sample_points(focus_centers, beam_directions, focus_lengths, focus_width,
                              reference_volume_filepath, samples_per_axis=9, chunk_size=2000):
    """Yield (indices, (m*K, 3) world points) chunks sampling each focus
    ellipsoid on a regular grid restricted to the unit ball (K points per
    focus). Foci with a NaN center/direction/length are skipped."""
    centers = np.asarray(focus_centers, dtype=float).reshape(-1, 3)
    dirs = np.asarray(beam_directions, dtype=float).reshape(-1, 3)
    lengths = np.broadcast_to(np.asarray(focus_lengths, dtype=float), (len(centers),))

    g = np.linspace(-1.0, 1.0, samples_per_axis)
    unit = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1).reshape(-1, 3)
    unit = unit[np.linalg.norm(unit, axis=1) <= 1.0]  # (K, 3)

    a, b, _ = _focus_ellipsoid_radii(1.0, focus_width, reference_volume_filepath)

    valid = np.all(np.isfinite(centers), axis=1) & np.all(np.isfinite(dirs), axis=1) & np.isfinite(lengths)
    idx_valid = np.where(valid)[0]

    for start in range(0, len(idx_valid), chunk_size):
        idx = idx_valid[start:start + chunk_size]
        n = dirs[idx] / np.linalg.norm(dirs[idx], axis=1, keepdims=True)
        ref = np.where(np.abs(n[:, 2:3]) > 0.95, [[0.0, 1.0, 0.0]], [[0.0, 0.0, 1.0]])
        u = np.cross(ref, n)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(n, u)
        c = lengths[idx] / 2.0
        # (m, K, 3) world sample points
        pts = (centers[idx, None, :]
               + unit[None, :, 0:1] * a * u[:, None, :]
               + unit[None, :, 1:2] * b * v[:, None, :]
               + unit[None, :, 2:3] * c[:, None, None] * n[:, None, :])
        yield idx, pts.reshape(-1, 3)


def _lookup_volume(volume, inv_affine, points, outside):
    """Nearest-voxel values of ``volume`` at world ``points`` (``outside``
    where a point falls outside the volume)."""
    ijk = np.rint(points @ inv_affine[:3, :3].T + inv_affine[:3, 3]).astype(int)
    inside = np.all((ijk >= 0) & (ijk < np.asarray(volume.shape)), axis=1)
    values = np.full(len(points), outside, dtype=volume.dtype)
    values[inside] = volume[ijk[inside, 0], ijk[inside, 1], ijk[inside, 2]]
    return values


def load_clearance_map(avoid_roi_filepath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Distance (mm) from every voxel to the nearest avoid-ROI voxel (0
    inside the ROI), with the inverse affine, for
    estimate_focus_avoid_clearance()."""
    from scipy.ndimage import distance_transform_edt

    mask, inv_affine = load_roi_masks([avoid_roi_filepath])[0]
    voxel_size = np.linalg.norm(nib.load(avoid_roi_filepath).affine[:3, :3], axis=0)
    if not mask.any():
        return np.full(mask.shape, np.inf), inv_affine
    return distance_transform_edt(~mask, sampling=voxel_size), inv_affine


def estimate_focus_avoid_clearance(focus_centers: np.ndarray,
                                   beam_directions: np.ndarray,
                                   focus_lengths: np.ndarray,
                                   focus_width: float,
                                   reference_volume_filepath: str,
                                   clearance_map,
                                   samples_per_axis: int = 9,
                                   chunk_size: int = 2000) -> np.ndarray:
    """Approximate clearance (mm) between each focus ellipsoid and the
    avoid ROI: the smallest distance from any of the ellipsoid's sample
    points (see estimate_focus_roi_fractions) to the avoid ROI, 0 if the
    focus overlaps it. ``clearance_map`` is the output of
    load_clearance_map(). Returns (N,) float, NaN where the focus is NaN.
    """
    distances, inv_affine = clearance_map
    out = np.full(len(np.asarray(focus_centers, dtype=float).reshape(-1, 3)), np.nan)
    for idx, flat in _iter_focus_sample_points(focus_centers, beam_directions, focus_lengths, focus_width,
                                               reference_volume_filepath, samples_per_axis, chunk_size):
        values = _lookup_volume(distances, inv_affine, flat, outside=np.inf)
        out[idx] = values.reshape(len(idx), -1).min(axis=1)
    return out


def avoid_margin_utility(avoid_fraction, clearance_mm,
                         max_avoid_overlap_fraction: float, avoid_margin_mm: float):
    """How far a focus stays from the avoid limit, in [0, 1] (1 = safest).

    - Focus overlapping the avoid ROI: 0.5 * (1 - overlap / allowed
      overlap), i.e. 0 at the rejection limit, 0.5 at no overlap.
    - Focus clear of it: 0.5 + 0.5 * clearance / avoid_margin_mm, capped
      at 1 once the focus is ``avoid_margin_mm`` away.

    Continuous at the boundary (both give 0.5 when the focus just touches
    the avoid ROI), so the score rises steadily with distance from the
    limit. Accepts scalars or arrays.
    """
    frac = np.asarray(avoid_fraction, dtype=float)
    clearance = np.asarray(clearance_mm, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        overlapping = 0.5 * (1.0 - frac / max_avoid_overlap_fraction) if max_avoid_overlap_fraction > 0 else 0.0 * frac
        clear = 0.5 + 0.5 * np.clip(clearance / avoid_margin_mm, 0.0, 1.0) if avoid_margin_mm > 0 else 1.0 + 0.0 * frac
    u = np.where(frac > 0, np.clip(overlapping, 0.0, 0.5), clear)
    return float(u) if u.ndim == 0 else u


def prepare_acoustic_simulation(vertex_number: int,
                                output_path: str,
                                target_roi_filepath: str,
                                t1_filepath: str,
                                max_distance: float,
                                min_distance: float,
                                transducer_diameter: float,
                                max_angle: float,
                                offset: float,
                                additional_offset: float,
                                transducer_surface_model_filepath: str,
                                focal_distance_list: Sequence[float],
                                flhm_list: Sequence[float],
                                placement_scene_template_filepath: str,
                                ID="",
                                skip_viewer=False,
                                roll_degrees: float = 0.0,
                                orientation_mode: str = "vertex_normal",
                                avoid_roi_filepath: Optional[str] = None,
                                focus_depth_fraction: float = 0.5,
                                clamp_focal_distance: bool = False,
                                avoid_mode: str = "focus",
                                use_ellipsoid_overlap_check: bool = True,
                                min_target_overlap_fraction: float = 0.0,
                                max_avoid_overlap_fraction: float = 0.2,
                                avoid_margin_mm: float = 10.0) -> str:
    """End-to-end preparation for one candidate vertex (simulation folder),
    with target/avoid-region checks.

    Returns the path of the generated BabelBrain trajectory file. Raises
    PlacementRejected (and writes nothing) if the placement fails any of
    the rules below.

    orientation_mode sets the transducer's beam axis at the chosen vertex:
    - "vertex_normal" (default here): along the (negated) skin normal —
      the same beam the candidate maps are computed for.
    - "target_centered": aimed at the target ROI's center of gravity.

    In both modes the focus is placed on that beam axis, at
    ``focus_depth_fraction`` along the longest segment where the axis
    crosses the target ROI (0 = near edge, 0.5 = middle, 1 = far edge).

    Avoidance / focus rules
    -----------------------
    - The beam axis must cross the target ROI.
    - focal distance (skin -> focus + additional_offset) must lie within
      [min_distance, max_distance]; out-of-range values are clamped
      instead if ``clamp_focal_distance``.
    - ``use_ellipsoid_overlap_check``: the voxelized focus ellipsoid must
      overlap the target by > 0 and >= ``min_target_overlap_fraction`` of
      its volume, and (if an avoid ROI is given) overlap the avoid ROI by
      <= ``max_avoid_overlap_fraction`` of its volume.
    - ``avoid_mode``: "focus" uses only the overlap check above;
      "proximal" also rejects beams that enter the avoid ROI between the
      skin and the focus; "path" rejects beams that cross the avoid ROI
      anywhere (within 200 mm).

    The BabelBrain trajectory is anchored at the focus center, which lies
    on the beam axis in both orientation modes.

    ``avoid_margin_mm`` only affects the placement report (the estimated
    focus-avoid clearance and its avoid_margin_utility), not acceptance.
    """
    import scipy
    import json
    import tempfile

    if avoid_mode not in AVOID_MODES:
        raise ValueError(f"avoid_mode must be one of {AVOID_MODES}, got {avoid_mode!r}")

    if len(ID)==0:
        suffix="vtx" + str(vertex_number)
    else:
        suffix = ID

    target_roi_filename = os.path.split(target_roi_filepath)[1]
    target_roi_name = target_roi_filename.replace(".nii", "").replace(".gz", "")
    target_stl = os.path.join(output_path, f"{target_roi_name}_3Dmodel.stl")

    avoid_stl = None
    if avoid_roi_filepath is not None:
        avoid_roi_name = os.path.split(avoid_roi_filepath)[1].replace(".nii", "").replace(".gz", "")
        avoid_stl = os.path.join(output_path, f"{avoid_roi_name}_3Dmodel.stl")

    def _reject(reason):
        message = f"Placement for vertex {vertex_number} rejected: {reason}."
        print(message)
        raise PlacementRejected(message)

    # --- Beam axis
    skin_coordinates, skin_normals = compute_surface_metrics(os.path.join(output_path, "skin.surf.gii"))
    vertex_coordinates = skin_coordinates[vertex_number]
    if orientation_mode == "target_centered":
        vertex_vector = unit_vector(roi_center_of_gravity(target_roi_filepath) - vertex_coordinates)
    else:
        vertex_vector = unit_vector(-skin_normals[vertex_number])

    # --- Avoid-path rule (legacy): beam must not cross the avoid ROI at all
    if avoid_mode == "path" and avoid_stl is not None:
        if first_avoid_depth_along_beam(vertex_coordinates, vertex_vector, avoid_stl) is not None:
            _reject("the beam crosses the avoid ROI (avoid_mode 'path')")

    # --- Focus on the beam axis, focal distance & FLHM
    focus_point = focus_along_beam(vertex_coordinates, vertex_vector, target_stl, focus_depth_fraction)
    if focus_point is None:
        _reject("the beam does not cross the target ROI")
    raw_focal_distance = float(np.linalg.norm(focus_point - vertex_coordinates) + additional_offset)
    focal_distance, reason = resolve_focal_distance(raw_focal_distance, min_distance, max_distance,
                                                    clamp_focal_distance)
    if reason:
        _reject(reason)
    if focal_distance != raw_focal_distance:
        print(f"Focal distance {raw_focal_distance:.1f} mm out of range [{min_distance}, {max_distance}] mm "
              f"-> clamped to {focal_distance:.1f} mm.")
    FLHM = compute_FLHM_for_focal_distance(focal_distance, focal_distance_list, flhm_list)
    focus_center = vertex_coordinates + vertex_vector * (focal_distance - additional_offset)
    focus_depth_from_skin = focal_distance - additional_offset

    # --- Poses (in memory until every check has passed)
    transducer_center_coordinates = vertex_coordinates - ((offset + additional_offset) * vertex_vector)
    position_matrix_Localite = create_Localite_position_matrix(transducer_center_coordinates, vertex_vector,
                                                                roll_degrees=roll_degrees)
    position_matrix_kPlan = convert_Localite_to_kPlan_position_matrix(position_matrix_Localite)
    focus_transform = position_matrix_kPlan.copy()
    focus_transform[0:3, 3] = focus_transform[0:3, 3] * 1000
    focus_transform[0:3, 3] = focus_transform[0:3, 3] + (vertex_vector * (offset + focal_distance))

    # --- Proximal rule: avoid ROI must not lie between skin and focus
    avoid_depth = None
    if avoid_stl is not None:
        avoid_depth = first_avoid_depth_along_beam(vertex_coordinates, vertex_vector, avoid_stl)
    if avoid_mode == "proximal" and avoid_depth is not None and 0.0 < avoid_depth < focus_depth_from_skin:
        _reject(f"the beam enters the avoid ROI at {avoid_depth:.1f} mm depth, before the focus "
                f"at {focus_depth_from_skin:.1f} mm (avoid_mode 'proximal')")

    report = {
        "vertex": int(vertex_number),
        "orientation_mode": orientation_mode,
        "roll_degrees": float(roll_degrees),
        "focus_depth_fraction": float(focus_depth_fraction),
        "focal_distance_mm": float(focal_distance),
        "focal_distance_unclamped_mm": raw_focal_distance,
        "FLHM_mm": float(FLHM),
        "focus_center_mm": [float(x) for x in focus_center],
        "avoid_roi": os.path.abspath(avoid_roi_filepath) if avoid_roi_filepath else None,
        "avoid_mode": avoid_mode,
        "avoid_entry_depth_mm": avoid_depth,
        "min_target_overlap_fraction": float(min_target_overlap_fraction),
        "max_avoid_overlap_fraction": float(max_avoid_overlap_fraction),
    }

    ellipsoid_basename = f"{target_roi_name}_{suffix}_Focus_{round(focal_distance,1)}mm"
    with tempfile.TemporaryDirectory() as tmp_dir:
        # --- Focus volume + exact overlap check
        tmp_focus_transform = os.path.join(tmp_dir, "focus_transform.txt")
        np.savetxt(tmp_focus_transform, focus_transform)
        tmp_ellipsoid_vol = os.path.join(tmp_dir, ellipsoid_basename + ".nii.gz")
        voxelize_ellipsoid_in_volume(FLHM, 5, tmp_focus_transform, t1_filepath, tmp_ellipsoid_vol)

        if use_ellipsoid_overlap_check:
            target_overlap = compute_binary_volume_overlap(tmp_ellipsoid_vol, target_roi_filepath)
            focus_voxels = max(target_overlap["a_voxels"], 1)
            target_fraction = target_overlap["intersection_voxels"] / focus_voxels
            print(f"Focus/target overlap: {target_overlap['intersection_voxels']}/{focus_voxels} voxels "
                  f"({100.0 * target_fraction:.1f}% of focus)")
            avoid_fraction = None
            if avoid_roi_filepath is not None:
                avoid_overlap = compute_binary_volume_overlap(tmp_ellipsoid_vol, avoid_roi_filepath)
                avoid_fraction = avoid_overlap["intersection_voxels"] / focus_voxels
                print(f"Focus/avoid overlap: {avoid_overlap['intersection_voxels']}/{focus_voxels} voxels "
                      f"({100.0 * avoid_fraction:.1f}% of focus)")
            if avoid_roi_filepath is not None:
                clearance = float(estimate_focus_avoid_clearance(
                    [focus_center], [vertex_vector], [FLHM], 5, t1_filepath,
                    load_clearance_map(avoid_roi_filepath))[0])
                report["avoid_clearance_mm_estimated"] = clearance
                report["avoid_margin_utility"] = avoid_margin_utility(
                    avoid_fraction, clearance, max_avoid_overlap_fraction, avoid_margin_mm)
            report.update({"focus_voxels": int(focus_voxels),
                           "focus_in_target_fraction": float(target_fraction),
                           "focus_in_avoid_fraction": None if avoid_fraction is None else float(avoid_fraction)})
            reason = focus_overlap_verdict(target_fraction, avoid_fraction,
                                           min_target_overlap_fraction, max_avoid_overlap_fraction)
            if reason:
                _reject(reason)

        # --- Accepted: write all outputs
        output_path_vtx = os.path.join(output_path, suffix)
        os.makedirs(output_path_vtx, exist_ok=True)
        ellipsoid_vol = os.path.join(output_path_vtx, ellipsoid_basename + ".nii.gz")
        shutil.copyfile(tmp_ellipsoid_vol, ellipsoid_vol)

    scipy.io.savemat(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_Localite.mat"),
                     {'position_matrix': position_matrix_Localite})
    np.savetxt(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_Localite.txt"),
               position_matrix_Localite)

    xml = create_fake_XML_structure_for_Localite(position_matrix_Localite,
                                                 f"transducer_position_{target_roi_name}_{suffix}", 0, 0)
    with open(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_TransducerPosition_Localite_dummyXML.txt"), "a") as f:
        f.write(xml)

    # --- k-Plan
    scipy.io.savemat(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_kPlan.mat"),
                     {'position_matrix': position_matrix_kPlan})
    np.savetxt(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_kPlan.txt"),
               position_matrix_kPlan)

    # --- Brainsight & Babelbrain trajectories
    position_matrix_SimNIBS = create_SimNIBS_position_matrix(transducer_center_coordinates, vertex_vector,
                                                              roll_degrees=roll_degrees)

    export_Brainsight_trajectory(position_matrix_SimNIBS,
                                 os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_Trajectory_Brainsight.txt"))

    babelbrain_trajectory_path = os.path.join(
        output_path_vtx, f"{target_roi_name}_{suffix}_Trajectory_BabelBrain.txt")
    export_BabelBrain_trajectory(position_matrix_SimNIBS,
                                 focus_center,
                                 babelbrain_trajectory_path,
                                 roi_name=f"{target_roi_name}_{suffix}")

    # --- Transducer model
    transform = position_matrix_kPlan.copy()
    transform[0:3, 3] = transform[0:3, 3] * 1000  # back to mm for Workbench affine
    transform_filepath = os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_Transducer.txt")
    np.savetxt(transform_filepath, transform)

    transducer_out = os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_TransducerModel.surf.gii")
    if transducer_surface_model_filepath:
        transform_surface_model(transducer_surface_model_filepath, transform_filepath, transducer_out, "CEREBELLUM")
    else:
        # Defensive fallback for direct-Python callers that don't
        # pre-resolve a model path themselves (PlanTUS_wrapper.py
        # always does, and always uses the generic model — see its
        # "Transducer model creation" block).
        create_surface_transducer_model(transducer_diameter / 2, offset + additional_offset, transducer_out)
        transform_surface_model(transducer_out, transform_filepath, transducer_out, "CEREBELLUM")

    # --- .kps for k-Plan
    create_kps_file_for_kPlan(
        os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_kPlan.mat"),
        f"{target_roi_name}_{suffix}_TransducerPosition_kPlan"
    )

    # --- Focus ellipsoid (surface); the volume was written above
    focus_transform_path = os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PositionMatrix_Focus.txt")
    np.savetxt(focus_transform_path, focus_transform)

    ellipsoid_surf = os.path.join(output_path_vtx, ellipsoid_basename + ".surf.gii")
    create_surface_ellipsoid(FLHM, 5, focus_transform_path, t1_filepath, ellipsoid_surf)

    # --- Placement report (focus position and target/avoid overlap)
    with open(os.path.join(output_path_vtx, f"{target_roi_name}_{suffix}_PlacementReport.json"), "w") as f:
        json.dump(report, f, indent=2)

    # --- Optional Workbench scene (never opened/required by PlanTUS
    # itself — just a data file for anyone who wants to inspect this
    # saved placement in Workbench directly). Paths are absolute rather
    # than relative to the scene file's own location: fixed folder
    # depth isn't safe now that output_folder lets the base output
    # directory sit anywhere. The template's BasePathType=AUTOMATIC
    # setting means Workbench correctly resolves absolute paths as
    # absolute regardless of the scene file's own location.
    skin_surf_filepath = os.path.join(output_path, "skin.surf.gii")
    scene_variable_names = [
        'SKIN_SURFACE_FILENAME', 'SKIN_SURFACE_FILEPATH',
        'T1_FILENAME', 'T1_FILEPATH',
        'MASK_FILENAME', 'MASK_FILEPATH',
        'TRANSDUCER_SURFACE_FILENAME', 'TRANSDUCER_SURFACE_FILEPATH',
        'FOCUS_VOLUME_FILENAME', 'FOCUS_VOLUME_FILEPATH',
        'FOCUS_SURFACE_FILENAME', 'FOCUS_SURFACE_FILEPATH'
    ]
    scene_variable_values = [
        os.path.basename(skin_surf_filepath), os.path.abspath(skin_surf_filepath),
        os.path.basename(t1_filepath), os.path.abspath(t1_filepath),
        os.path.basename(target_roi_filepath), os.path.abspath(target_roi_filepath),
        os.path.basename(transducer_out), os.path.abspath(transducer_out),
        os.path.basename(ellipsoid_vol), os.path.abspath(ellipsoid_vol),
        os.path.basename(ellipsoid_surf), os.path.abspath(ellipsoid_surf),
    ]
    try:
        create_scene(placement_scene_template_filepath,
                    os.path.join(output_path_vtx, "scene.scene"),
                    scene_variable_names,
                    scene_variable_values)
    except Exception as e:
        # Purely optional output — never let a missing/unreadable
        # template (or any other issue building the scene file) fail
        # the actual placement generation over it.
        print(f"Warning: could not create Workbench scene file ({e}); skipping.")

    print(f"Placement for vertex {vertex_number} accepted and saved to:\n  {output_path_vtx}")

    # --- Visualize results
    if skip_viewer:
        return babelbrain_trajectory_path
    from Viewer import FinalResultViewer
    from PyQt5.QtWidgets import QDialog,QVBoxLayout
    DlgResults=QDialog()
    DlgResults.setWindowTitle("Trajectory Results")

    layout = QVBoxLayout()
    DlgResults.setLayout(layout)

    gifti_files = []
    gifti_files.append(output_path+os.sep+'skin.surf.gii')
    gifti_files.append(transducer_out)

    widget = FinalResultViewer(gifti_files)
    layout.addWidget(widget)
    DlgResults.resize(600, 600)
    DlgResults.exec()
    return babelbrain_trajectory_path
