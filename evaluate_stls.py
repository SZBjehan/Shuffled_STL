#!/usr/bin/env python3

import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
import trimesh

from shapely.ops import unary_union
from shapely.geometry import GeometryCollection

import matplotlib.pyplot as plt


# ------------------------------------------------------------
# Load STL
# ------------------------------------------------------------

def load_mesh(path):
    mesh = trimesh.load(path, force="mesh")

    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(
            [geom for geom in mesh.geometry.values()]
        )

    mesh.process(validate=True)

    return mesh


# ------------------------------------------------------------
# Output folder structure
# ------------------------------------------------------------

def make_output_dirs(stl_a, stl_b, output_root="./evaluate_stl_output", case_name=None):
    """
    Creates this structure:

    ./evaluate_stl_output/
    └── STL_A__vs__STL_B/
        ├── reports/
        │   ├── summary.json
        │   └── layerwise.csv
        └── plots/
            └── layerwise_iou.png
    """

    a_stem = Path(stl_a).stem
    b_stem = Path(stl_b).stem

    if case_name is None:
        case_name = f"{a_stem}__vs__{b_stem}"

    base_dir = Path(output_root) / case_name
    reports_dir = base_dir / "reports"
    plots_dir = base_dir / "plots"

    reports_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    return {
        "base_dir": base_dir,
        "reports_dir": reports_dir,
        "plots_dir": plots_dir,
    }


# ------------------------------------------------------------
# Alignment check
# ------------------------------------------------------------

def principal_axes(mesh):
    vertices = np.asarray(mesh.vertices)
    centered = vertices - vertices.mean(axis=0)

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)

    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    return eigvals, eigvecs


def angle_between_axes(vec_a, vec_b):
    dot = abs(np.dot(vec_a, vec_b))
    dot = np.clip(dot, -1.0, 1.0)
    return math.degrees(math.acos(dot))


def check_alignment(mesh_a, mesh_b, tolerance_mm):
    bounds_a = mesh_a.bounds
    bounds_b = mesh_b.bounds

    centroid_a = mesh_a.centroid
    centroid_b = mesh_b.centroid

    extents_a = mesh_a.extents
    extents_b = mesh_b.extents

    centroid_distance = float(np.linalg.norm(centroid_a - centroid_b))
    bbox_min_distance = float(np.linalg.norm(bounds_a[0] - bounds_b[0]))
    bbox_max_distance = float(np.linalg.norm(bounds_a[1] - bounds_b[1]))

    extent_diff = np.linalg.norm(extents_a - extents_b)
    reference_extent = max(np.linalg.norm(extents_a), 1e-9)
    extent_diff_percent = float((extent_diff / reference_extent) * 100.0)

    try:
        _, axes_a = principal_axes(mesh_a)
        _, axes_b = principal_axes(mesh_b)

        pca_axis_angles = [
            angle_between_axes(axes_a[:, i], axes_b[:, i])
            for i in range(3)
        ]

        max_pca_angle = float(max(pca_axis_angles))

    except Exception:
        pca_axis_angles = None
        max_pca_angle = None

    needs_alignment = False
    reasons = []

    if centroid_distance > tolerance_mm:
        needs_alignment = True
        reasons.append(
            f"Centroid distance is {centroid_distance:.4f} mm, "
            f"which is greater than tolerance {tolerance_mm:.4f} mm."
        )

    if bbox_min_distance > tolerance_mm or bbox_max_distance > tolerance_mm:
        needs_alignment = True
        reasons.append(
            f"Bounding boxes differ by more than tolerance. "
            f"Min corner difference: {bbox_min_distance:.4f} mm, "
            f"max corner difference: {bbox_max_distance:.4f} mm."
        )

    if max_pca_angle is not None and max_pca_angle > 5.0:
        reasons.append(
            f"PCA axes differ by up to {max_pca_angle:.2f} degrees. "
            f"This may indicate rotation, but PCA is unreliable for symmetric objects."
        )

    if not reasons:
        reasons.append("Meshes appear to be in the same coordinate frame.")

    return {
        "needs_alignment": needs_alignment,
        "tolerance_mm": tolerance_mm,
        "centroid_a": centroid_a.tolist(),
        "centroid_b": centroid_b.tolist(),
        "centroid_distance_mm": centroid_distance,
        "bbox_min_distance_mm": bbox_min_distance,
        "bbox_max_distance_mm": bbox_max_distance,
        "extent_a_mm": extents_a.tolist(),
        "extent_b_mm": extents_b.tolist(),
        "extent_difference_percent": extent_diff_percent,
        "pca_axis_angles_degrees": pca_axis_angles,
        "max_pca_axis_angle_degrees": max_pca_angle,
        "reasons": reasons,
    }


# ------------------------------------------------------------
# Global 3D voxel IoU
# ------------------------------------------------------------

def occupied_points(mesh, points):
    """
    Returns True for points inside the mesh.

    Note:
    mesh.contains() works best for watertight STL files.
    """
    return mesh.contains(points)


def compute_global_voxel_iou(mesh_a, mesh_b, voxel_pitch, chunk_points=500_000):
    bounds = np.vstack([mesh_a.bounds, mesh_b.bounds])

    xyz_min = bounds.min(axis=0) - voxel_pitch
    xyz_max = bounds.max(axis=0) + voxel_pitch

    xs = np.arange(xyz_min[0] + voxel_pitch / 2, xyz_max[0], voxel_pitch)
    ys = np.arange(xyz_min[1] + voxel_pitch / 2, xyz_max[1], voxel_pitch)
    zs = np.arange(xyz_min[2] + voxel_pitch / 2, xyz_max[2], voxel_pitch)

    nx, ny, nz = len(xs), len(ys), len(zs)
    total_grid_voxels = nx * ny * nz

    if total_grid_voxels == 0:
        raise ValueError("Voxel grid is empty. Check STL dimensions and voxel pitch.")

    points_per_z_slice = nx * ny
    z_chunk_size = max(1, chunk_points // max(points_per_z_slice, 1))

    count_a = 0
    count_b = 0
    count_intersection = 0
    count_union = 0
    count_a_only = 0
    count_b_only = 0

    for start in range(0, nz, z_chunk_size):
        end = min(start + z_chunk_size, nz)
        z_chunk = zs[start:end]

        xx, yy, zz = np.meshgrid(xs, ys, z_chunk, indexing="ij")
        points = np.column_stack([
            xx.ravel(),
            yy.ravel(),
            zz.ravel()
        ])

        occ_a = occupied_points(mesh_a, points)
        occ_b = occupied_points(mesh_b, points)

        both = occ_a & occ_b
        either = occ_a | occ_b
        a_only = occ_a & ~occ_b
        b_only = occ_b & ~occ_a

        count_a += int(np.sum(occ_a))
        count_b += int(np.sum(occ_b))
        count_intersection += int(np.sum(both))
        count_union += int(np.sum(either))
        count_a_only += int(np.sum(a_only))
        count_b_only += int(np.sum(b_only))

    if count_union == 0:
        iou = 0.0
    else:
        iou = count_intersection / count_union

    a_covered_by_b = count_intersection / count_a if count_a > 0 else 0.0
    b_covered_by_a = count_intersection / count_b if count_b > 0 else 0.0

    voxel_volume = voxel_pitch ** 3

    return {
        "method": "3d_voxel_iou",
        "voxel_pitch_mm": voxel_pitch,
        "grid_shape": [nx, ny, nz],
        "total_grid_voxels": int(total_grid_voxels),

        "occupied_voxels_a": int(count_a),
        "occupied_voxels_b": int(count_b),
        "intersection_voxels": int(count_intersection),
        "union_voxels": int(count_union),
        "a_only_voxels": int(count_a_only),
        "b_only_voxels": int(count_b_only),

        "design_match_iou": float(iou),
        "design_match_percent": float(iou * 100.0),

        "a_covered_by_b_percent": float(a_covered_by_b * 100.0),
        "b_covered_by_a_percent": float(b_covered_by_a * 100.0),

        "missing_from_b_relative_to_a_percent": float((1.0 - a_covered_by_b) * 100.0),
        "extra_in_b_relative_to_b_percent": float((1.0 - b_covered_by_a) * 100.0),

        "approx_volume_a_mm3": float(count_a * voxel_volume),
        "approx_volume_b_mm3": float(count_b * voxel_volume),
        "approx_intersection_volume_mm3": float(count_intersection * voxel_volume),
        "approx_union_volume_mm3": float(count_union * voxel_volume),
    }


# ------------------------------------------------------------
# Layer-wise 2D IoU
# ------------------------------------------------------------

def section_polygon(mesh, z_value):
    """
    Creates a 2D polygon cross-section of a mesh at height z_value.
    Returns a Shapely geometry.
    """
    section = mesh.section(
        plane_origin=[0, 0, z_value],
        plane_normal=[0, 0, 1]
    )

    if section is None:
        return GeometryCollection()

    try:
        path_2d, _ = section.to_planar()
    except Exception:
        try:
            path_2d, _ = section.to_2D()
        except Exception:
            return GeometryCollection()

    try:
        polygons = path_2d.polygons_full
    except Exception:
        try:
            polygons = path_2d.polygons_closed
        except Exception:
            return GeometryCollection()

    valid_polygons = []

    for polygon in polygons:
        if polygon is None:
            continue

        if polygon.area <= 0:
            continue

        if not polygon.is_valid:
            polygon = polygon.buffer(0)

        if not polygon.is_empty and polygon.area > 0:
            valid_polygons.append(polygon)

    if not valid_polygons:
        return GeometryCollection()

    merged = unary_union(valid_polygons)

    if not merged.is_valid:
        merged = merged.buffer(0)

    return merged


def compute_layerwise_iou(mesh_a, mesh_b, layer_height):
    z_min = min(mesh_a.bounds[0][2], mesh_b.bounds[0][2])
    z_max = max(mesh_a.bounds[1][2], mesh_b.bounds[1][2])

    z_values = np.arange(
        z_min + layer_height / 2,
        z_max,
        layer_height
    )

    rows = []

    for layer_index, z in enumerate(z_values):
        poly_a = section_polygon(mesh_a, z)
        poly_b = section_polygon(mesh_b, z)

        area_a = poly_a.area if not poly_a.is_empty else 0.0
        area_b = poly_b.area if not poly_b.is_empty else 0.0

        if area_a == 0.0 and area_b == 0.0:
            intersection_area = 0.0
            union_area = 0.0
            iou = 1.0
            a_covered_by_b = 1.0
            b_covered_by_a = 1.0

        else:
            intersection = poly_a.intersection(poly_b)
            union = poly_a.union(poly_b)

            intersection_area = intersection.area if not intersection.is_empty else 0.0
            union_area = union.area if not union.is_empty else 0.0

            iou = intersection_area / union_area if union_area > 0 else 0.0
            a_covered_by_b = intersection_area / area_a if area_a > 0 else 0.0
            b_covered_by_a = intersection_area / area_b if area_b > 0 else 0.0

        rows.append({
            "layer_index": int(layer_index),
            "z_mm": float(z),
            "area_a_mm2": float(area_a),
            "area_b_mm2": float(area_b),
            "intersection_area_mm2": float(intersection_area),
            "union_area_mm2": float(union_area),
            "layer_iou": float(iou),
            "layer_iou_percent": float(iou * 100.0),
            "a_covered_by_b_percent": float(a_covered_by_b * 100.0),
            "b_covered_by_a_percent": float(b_covered_by_a * 100.0),
        })

    return rows


def compute_global_iou_from_layers(layer_rows, layer_height):
    """
    Fast global design-match estimate.

    Instead of using expensive 3D voxel contains(), this integrates the
    layer-wise 2D cross-section areas over Z:

        global IoU ≈ sum(intersection_area * layer_height) /
                     sum(union_area * layer_height)

    This is usually much faster and more stable for layer-based AM analysis.
    """

    total_area_a = 0.0
    total_area_b = 0.0
    total_intersection_area = 0.0
    total_union_area = 0.0

    for row in layer_rows:
        total_area_a += row["area_a_mm2"]
        total_area_b += row["area_b_mm2"]
        total_intersection_area += row["intersection_area_mm2"]
        total_union_area += row["union_area_mm2"]

    volume_a = total_area_a * layer_height
    volume_b = total_area_b * layer_height
    intersection_volume = total_intersection_area * layer_height
    union_volume = total_union_area * layer_height

    global_iou = intersection_volume / union_volume if union_volume > 0 else 0.0
    a_covered_by_b = intersection_volume / volume_a if volume_a > 0 else 0.0
    b_covered_by_a = intersection_volume / volume_b if volume_b > 0 else 0.0

    return {
        "method": "layer_integrated_2d_iou",
        "layer_height_mm": layer_height,

        "approx_volume_a_mm3": float(volume_a),
        "approx_volume_b_mm3": float(volume_b),
        "approx_intersection_volume_mm3": float(intersection_volume),
        "approx_union_volume_mm3": float(union_volume),

        "design_match_iou": float(global_iou),
        "design_match_percent": float(global_iou * 100.0),

        "a_covered_by_b_percent": float(a_covered_by_b * 100.0),
        "b_covered_by_a_percent": float(b_covered_by_a * 100.0),

        "missing_from_b_relative_to_a_percent": float((1.0 - a_covered_by_b) * 100.0),
        "extra_in_b_relative_to_b_percent": float((1.0 - b_covered_by_a) * 100.0),
    }


# ------------------------------------------------------------
# Save outputs
# ------------------------------------------------------------

def save_layer_csv(rows, path):
    if not rows:
        return

    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_layer_plot(rows, path, zoom_y=False):
    if not rows:
        return

    layers = [r["layer_index"] for r in rows]
    ious = [r["layer_iou_percent"] for r in rows]

    plt.figure(figsize=(10, 5))
    plt.plot(layers, ious, marker="o", linewidth=1)
    plt.xlabel("Layer index")
    plt.ylabel("Layer-wise IoU / overlap (%)")
    plt.title("Layer-wise STL overlap")

    if zoom_y:
        min_iou = min(ious)
        y_min = max(0, math.floor(min_iou - 2))
        plt.ylim(y_min, 100.5)
    else:
        plt.ylim(0, 105)

    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def summarize_layerwise(rows):
    if not rows:
        return {}

    ious = np.array([r["layer_iou"] for r in rows], dtype=float)

    worst_idx = int(np.argmin(ious))
    best_idx = int(np.argmax(ious))

    return {
        "num_layers_compared": int(len(rows)),
        "mean_layer_iou_percent": float(np.mean(ious) * 100.0),
        "median_layer_iou_percent": float(np.median(ious) * 100.0),
        "min_layer_iou_percent": float(np.min(ious) * 100.0),
        "max_layer_iou_percent": float(np.max(ious) * 100.0),
        "std_layer_iou_percent": float(np.std(ious) * 100.0),

        "worst_layer_index": rows[worst_idx]["layer_index"],
        "worst_layer_z_mm": rows[worst_idx]["z_mm"],
        "worst_layer_iou_percent": rows[worst_idx]["layer_iou_percent"],

        "best_layer_index": rows[best_idx]["layer_index"],
        "best_layer_z_mm": rows[best_idx]["z_mm"],
        "best_layer_iou_percent": rows[best_idx]["layer_iou_percent"],
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Compare two STL files using layer-wise 2D IoU and optional 3D voxel IoU."
    )

    parser.add_argument("stl_a", help="Path to first STL file, usually original design.")
    parser.add_argument("stl_b", help="Path to second STL file, usually modified design.")

    parser.add_argument(
        "--global-method",
        choices=["layer", "voxel", "both", "none"],
        default="layer",
        help=(
            "Global overlap method. "
            "'layer' is fast and integrates layer-wise 2D IoU. "
            "'voxel' is slower and uses 3D voxel contains(). "
            "'both' computes both. "
            "Default: layer"
        )
    )

    parser.add_argument(
        "--voxel-pitch",
        type=float,
        default=0.5,
        help="Voxel size in mm for optional global 3D voxel IoU. Smaller is more accurate but slower. Default: 0.5"
    )

    parser.add_argument(
        "--layer-height",
        type=float,
        default=0.2,
        help="Layer height in mm for layer-wise 2D IoU. Default: 0.2"
    )

    parser.add_argument(
        "--alignment-tolerance",
        type=float,
        default=0.25,
        help="Tolerance in mm for detecting possible misalignment. Default: 0.25"
    )

    parser.add_argument(
        "--output-root",
        default="./evaluate_stl_output",
        help="Root folder for outputs. Default: ./evaluate_stl_output"
    )

    parser.add_argument(
        "--case-name",
        default=None,
        help="Optional custom case folder name. Default: STL_A__vs__STL_B"
    )

    parser.add_argument(
        "--zoom-plot",
        action="store_true",
        help="Zoom y-axis of layer-wise plot around the observed IoU values."
    )

    args = parser.parse_args()

    dirs = make_output_dirs(
        args.stl_a,
        args.stl_b,
        output_root=args.output_root,
        case_name=args.case_name
    )

    print("Output folder:")
    print(f"- {dirs['base_dir']}")

    mesh_a = load_mesh(args.stl_a)
    mesh_b = load_mesh(args.stl_b)

    print("\nLoaded meshes.")
    print(f"A vertices/faces: {len(mesh_a.vertices)} / {len(mesh_a.faces)}")
    print(f"B vertices/faces: {len(mesh_b.vertices)} / {len(mesh_b.faces)}")

    if not mesh_a.is_watertight:
        print("WARNING: Mesh A is not watertight. Voxel IoU may be less reliable.")

    if not mesh_b.is_watertight:
        print("WARNING: Mesh B is not watertight. Voxel IoU may be less reliable.")

    print("\nChecking alignment...")
    alignment_report = check_alignment(
        mesh_a,
        mesh_b,
        tolerance_mm=args.alignment_tolerance
    )

    for reason in alignment_report["reasons"]:
        print(f"- {reason}")

    print("\nComputing layer-wise 2D IoU...")
    layer_rows = compute_layerwise_iou(
        mesh_a,
        mesh_b,
        layer_height=args.layer_height
    )

    layer_summary = summarize_layerwise(layer_rows)

    if layer_summary:
        print(
            f"Mean layer-wise IoU: "
            f"{layer_summary['mean_layer_iou_percent']:.2f}%"
        )

        print(
            f"Worst layer: {layer_summary['worst_layer_index']} "
            f"at z={layer_summary['worst_layer_z_mm']:.3f} mm, "
            f"IoU={layer_summary['worst_layer_iou_percent']:.2f}%"
        )

    layer_integrated_global_iou = None
    voxel_global_iou = None

    if args.global_method in {"layer", "both"}:
        print("\nComputing global design match from layer-wise overlap...")
        layer_integrated_global_iou = compute_global_iou_from_layers(
            layer_rows,
            layer_height=args.layer_height
        )
        print(
            f"Global design match from layers: "
            f"{layer_integrated_global_iou['design_match_percent']:.2f}%"
        )
        print(
            f"A covered by B: "
            f"{layer_integrated_global_iou['a_covered_by_b_percent']:.2f}%"
        )
        print(
            f"B covered by A: "
            f"{layer_integrated_global_iou['b_covered_by_a_percent']:.2f}%"
        )

    if args.global_method in {"voxel", "both"}:
        print("\nComputing global 3D voxel IoU...")
        print("Note: this can be slow or memory-heavy for large STLs.")
        voxel_global_iou = compute_global_voxel_iou(
            mesh_a,
            mesh_b,
            voxel_pitch=args.voxel_pitch
        )
        print(
            f"Global design match / 3D voxel IoU: "
            f"{voxel_global_iou['design_match_percent']:.2f}%"
        )
        print(
            f"A covered by B: "
            f"{voxel_global_iou['a_covered_by_b_percent']:.2f}%"
        )
        print(
            f"B covered by A: "
            f"{voxel_global_iou['b_covered_by_a_percent']:.2f}%"
        )

    json_path = dirs["reports_dir"] / "summary.json"
    csv_path = dirs["reports_dir"] / "layerwise.csv"
    plot_path = dirs["plots_dir"] / "layerwise_iou.png"

    final_report = {
        "input_files": {
            "stl_a": os.path.abspath(args.stl_a),
            "stl_b": os.path.abspath(args.stl_b),
        },
        "output_folders": {
            "base_dir": str(dirs["base_dir"]),
            "reports_dir": str(dirs["reports_dir"]),
            "plots_dir": str(dirs["plots_dir"]),
        },
        "settings": {
            "global_method": args.global_method,
            "voxel_pitch_mm": args.voxel_pitch,
            "layer_height_mm": args.layer_height,
            "alignment_tolerance_mm": args.alignment_tolerance,
            "zoom_plot": args.zoom_plot,
        },
        "mesh_info": {
            "mesh_a_vertices": int(len(mesh_a.vertices)),
            "mesh_a_faces": int(len(mesh_a.faces)),
            "mesh_b_vertices": int(len(mesh_b.vertices)),
            "mesh_b_faces": int(len(mesh_b.faces)),
            "mesh_a_watertight": bool(mesh_a.is_watertight),
            "mesh_b_watertight": bool(mesh_b.is_watertight),
            "mesh_a_volume_mm3": float(abs(mesh_a.volume)),
            "mesh_b_volume_mm3": float(abs(mesh_b.volume)),
        },
        "alignment_check": alignment_report,
        "global_iou_from_layers": layer_integrated_global_iou,
        "global_3d_iou_voxel": voxel_global_iou,
        "layerwise_2d_iou_summary": layer_summary,
    }

    with open(json_path, "w") as f:
        json.dump(final_report, f, indent=4)

    save_layer_csv(layer_rows, csv_path)
    save_layer_plot(layer_rows, plot_path, zoom_y=args.zoom_plot)

    print("\nSaved outputs:")
    print(f"- Base folder: {dirs['base_dir']}")
    print(f"- JSON summary: {json_path}")
    print(f"- Layer-wise CSV: {csv_path}")
    print(f"- Layer-wise plot: {plot_path}")


if __name__ == "__main__":
    main()
