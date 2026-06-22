# Script_1_mix_layers_safe.py

import json
import random
import itertools
import math
import importlib.util
from pathlib import Path

import numpy as np
import trimesh


def check_dependencies():
    """
    Trimesh needs shapely for polygon operations and mapbox_earcut
    for reliable polygon triangulation during extrusion.
    """
    required = ["shapely", "mapbox_earcut"]
    missing = []

    for package in required:
        if importlib.util.find_spec(package) is None:
            missing.append(package)

    if missing:
        raise ImportError(
            "Missing required packages: "
            + ", ".join(missing)
            + "\nInstall them with:\n"
            + "python -m pip install shapely mapbox_earcut"
        )


check_dependencies()

from shapely.ops import unary_union


def load_as_mesh(file_path):
    mesh = trimesh.load(file_path, force="mesh")

    if isinstance(mesh, trimesh.Scene):
        geometries = list(mesh.geometry.values())
        if not geometries:
            raise ValueError("The loaded scene contains no geometry.")
        mesh = trimesh.util.concatenate(geometries)

    if mesh.is_empty:
        raise ValueError("Loaded mesh is empty.")

    mesh.process(validate=True)

    print("\n--- Mesh Debug Info ---")
    print(f"Vertices: {len(mesh.vertices)}")
    print(f"Faces: {len(mesh.faces)}")
    print(f"Bounds: {mesh.bounds}")
    print(f"Watertight: {mesh.is_watertight}")
    print(f"Volume: {mesh.volume}")

    return mesh


def clean_shapely_geometry(geom):
    """
    Cleans invalid shapely geometries using buffer(0).
    """
    if geom is None or geom.is_empty:
        return None

    try:
        if not geom.is_valid:
            geom = geom.buffer(0)
    except Exception:
        return None

    if geom is None or geom.is_empty:
        return None

    return geom


def extract_layer_cross_sections(mesh, layer_height):
    """
    Slices the STL into layer cross-sections.

    Each layer stores:
    - original layer id
    - z midpoint
    - 2D polygons for extrusion
    - unioned 2D support geometry for overlap checking
    """
    z_min, z_max = mesh.bounds[0][2], mesh.bounds[1][2]

    print(f"Mesh Z min: {z_min}")
    print(f"Mesh Z max: {z_max}")
    print(f"Mesh height: {z_max - z_min}")
    print(f"Layer height: {layer_height}")

    z_levels = np.arange(
        z_min + layer_height / 2.0,
        z_max,
        layer_height
    )

    print(f"Expected slicing planes: {len(z_levels)}")

    layers = []

    failed_sections = 0
    empty_sections = 0
    polygon_failures = 0

    for original_layer_id, z_mid in enumerate(z_levels, start=1):
        section_3d = mesh.section(
            plane_origin=[0, 0, z_mid],
            plane_normal=[0, 0, 1]
        )

        if section_3d is None:
            empty_sections += 1
            continue

        try:
            if hasattr(section_3d, "to_2D"):
                section_2d, to_3d_transform = section_3d.to_2D()
            else:
                section_2d, to_3d_transform = section_3d.to_planar()

        except Exception as e:
            failed_sections += 1
            print(f"[Layer {original_layer_id}] 2D conversion failed at Z={z_mid}: {e}")
            continue

        polygons = []

        try:
            polygons = list(section_2d.polygons_full)
        except Exception as e:
            polygon_failures += 1
            print(f"[Layer {original_layer_id}] polygons_full failed: {e}")

            try:
                polygons = list(section_2d.polygons_closed)
                print(f"[Layer {original_layer_id}] Used polygons_closed fallback.")
            except Exception as e2:
                print(f"[Layer {original_layer_id}] polygons_closed also failed: {e2}")
                continue

        clean_polygons = []

        for poly in polygons:
            poly = clean_shapely_geometry(poly)

            if poly is None:
                continue

            if poly.area <= 0:
                continue

            clean_polygons.append(poly)

        if not clean_polygons:
            empty_sections += 1
            continue

        try:
            support_geometry = unary_union(clean_polygons)
            support_geometry = clean_shapely_geometry(support_geometry)
        except Exception:
            support_geometry = None

        if support_geometry is None or support_geometry.area <= 0:
            empty_sections += 1
            continue

        layers.append({
            "original_layer_id": original_layer_id,
            "z_mid": float(z_mid),
            "to_3d_transform": to_3d_transform,
            "polygons": clean_polygons,
            "support_geometry": support_geometry
        })

    print("\n--- Slicing Debug Summary ---")
    print(f"Valid layers extracted: {len(layers)}")
    print(f"Empty sections: {empty_sections}")
    print(f"2D conversion failures: {failed_sections}")
    print(f"Polygon extraction failures: {polygon_failures}")

    return layers, float(z_min), float(z_max)


def calculate_support_ratio(lower_layer, upper_layer, support_buffer=0.2):
    """
    Calculates how much of the upper layer is supported by the lower layer.

    support_ratio = area(upper ∩ buffered_lower) / area(upper)

    A value close to 1.0 means the upper layer is well supported.
    A value close to 0.0 means the upper layer has a large unsupported region.
    """
    lower_geom = lower_layer["support_geometry"]
    upper_geom = upper_layer["support_geometry"]

    if lower_geom is None or upper_geom is None:
        return 0.0

    if lower_geom.is_empty or upper_geom.is_empty:
        return 0.0

    upper_area = upper_geom.area

    if upper_area <= 0:
        return 0.0

    try:
        if support_buffer > 0:
            lower_support_area = lower_geom.buffer(support_buffer)
        else:
            lower_support_area = lower_geom

        lower_support_area = clean_shapely_geometry(lower_support_area)

        if lower_support_area is None:
            return 0.0

        intersection = upper_geom.intersection(lower_support_area)
        supported_area = intersection.area

        ratio = supported_area / upper_area

        return max(0.0, min(1.0, ratio))

    except Exception:
        return 0.0


def score_layer_sequence(
    sequence,
    layer_by_id,
    minimum_support_ratio=0.70,
    support_buffer=0.2
):
    """
    Scores a candidate sequence of layers.

    The sequence is valid only if every transition:
        lower layer -> upper layer
    has support ratio >= minimum_support_ratio.
    """
    transition_scores = []

    if len(sequence) < 2:
        return {
            "valid": True,
            "min_support_ratio": 1.0,
            "avg_support_ratio": 1.0,
            "transition_scores": transition_scores
        }

    for lower_id, upper_id in zip(sequence[:-1], sequence[1:]):
        lower_layer = layer_by_id[lower_id]
        upper_layer = layer_by_id[upper_id]

        support_ratio = calculate_support_ratio(
            lower_layer=lower_layer,
            upper_layer=upper_layer,
            support_buffer=support_buffer
        )

        transition_scores.append({
            "lower_layer": lower_id,
            "upper_layer": upper_id,
            "support_ratio": support_ratio
        })

    ratios = [item["support_ratio"] for item in transition_scores]

    min_ratio = min(ratios)
    avg_ratio = sum(ratios) / len(ratios)

    return {
        "valid": min_ratio >= minimum_support_ratio,
        "min_support_ratio": min_ratio,
        "avg_support_ratio": avg_ratio,
        "transition_scores": transition_scores
    }


def generate_candidate_orders(window, rng, max_candidate_attempts=5000):
    """
    Generates candidate shuffled orders for a window.

    For window_size=5:
        5! = 120 permutations, so it checks all.

    For larger windows:
        It samples a fixed number of random candidates.
    """
    window = list(window)
    n = len(window)

    if n <= 1:
        return [tuple(window)]

    total_permutations = math.factorial(n)

    if total_permutations <= max_candidate_attempts:
        candidates = list(itertools.permutations(window))
        rng.shuffle(candidates)
        return candidates

    candidates = set()
    attempts = 0
    max_attempts = max_candidate_attempts * 10

    while len(candidates) < max_candidate_attempts and attempts < max_attempts:
        shuffled = window[:]
        rng.shuffle(shuffled)
        candidates.add(tuple(shuffled))
        attempts += 1

    candidates = list(candidates)
    rng.shuffle(candidates)

    return candidates


def choose_safe_window_order(
    window,
    previous_layer_id,
    next_fixed_layer_id,
    layer_by_id,
    rng,
    minimum_support_ratio=0.70,
    support_buffer=0.2,
    max_candidate_attempts=5000
):
    """
    Chooses a safe shuffled order for one window.

    It checks:
    - previous layer -> first candidate layer
    - internal candidate transitions
    - last candidate layer -> next fixed layer, if provided

    If no safe shuffled order exists, it keeps the original window order.
    """
    original_window = tuple(window)

    if len(window) <= 1:
        score = score_layer_sequence(
            sequence=list(window),
            layer_by_id=layer_by_id,
            minimum_support_ratio=minimum_support_ratio,
            support_buffer=support_buffer
        )

        return list(window), {
            "original_window": list(original_window),
            "selected_window": list(window),
            "changed": False,
            "status": "window_too_small",
            "candidate_count": 1,
            "selected_score": score
        }

    candidates = generate_candidate_orders(
        window=window,
        rng=rng,
        max_candidate_attempts=max_candidate_attempts
    )

    valid_non_original = []
    valid_original_score = None

    best_invalid_candidate = None
    best_invalid_score = None

    for candidate in candidates:
        sequence_to_score = []

        if previous_layer_id is not None:
            sequence_to_score.append(previous_layer_id)

        sequence_to_score.extend(candidate)

        if next_fixed_layer_id is not None:
            sequence_to_score.append(next_fixed_layer_id)

        score = score_layer_sequence(
            sequence=sequence_to_score,
            layer_by_id=layer_by_id,
            minimum_support_ratio=minimum_support_ratio,
            support_buffer=support_buffer
        )

        if score["valid"]:
            if candidate != original_window:
                valid_non_original.append((candidate, score))
            else:
                valid_original_score = score
        else:
            if best_invalid_score is None:
                best_invalid_candidate = candidate
                best_invalid_score = score
            else:
                if score["min_support_ratio"] > best_invalid_score["min_support_ratio"]:
                    best_invalid_candidate = candidate
                    best_invalid_score = score

    if valid_non_original:
        # Choose the safest valid non-original candidate.
        # Ties remain random because candidates were shuffled first.
        selected_candidate, selected_score = max(
            valid_non_original,
            key=lambda item: (
                item[1]["min_support_ratio"],
                item[1]["avg_support_ratio"]
            )
        )

        status = "selected_safe_shuffle"
        changed = True

    elif valid_original_score is not None:
        selected_candidate = original_window
        selected_score = valid_original_score
        status = "no_safe_shuffle_found_kept_original"
        changed = False

    else:
        # Extremely conservative fallback.
        selected_candidate = original_window

        sequence_to_score = []

        if previous_layer_id is not None:
            sequence_to_score.append(previous_layer_id)

        sequence_to_score.extend(original_window)

        if next_fixed_layer_id is not None:
            sequence_to_score.append(next_fixed_layer_id)

        selected_score = score_layer_sequence(
            sequence=sequence_to_score,
            layer_by_id=layer_by_id,
            minimum_support_ratio=minimum_support_ratio,
            support_buffer=support_buffer
        )

        status = "no_valid_candidate_original_still_below_threshold"
        changed = False

    report = {
        "original_window": list(original_window),
        "selected_window": list(selected_candidate),
        "changed": changed,
        "status": status,
        "candidate_count": len(candidates),
        "valid_non_original_candidates": len(valid_non_original),
        "selected_score": selected_score
    }

    return list(selected_candidate), report


def create_safe_mixed_order(
    layers,
    preserve_ratio=0.20,
    window_size=5,
    seed=42,
    minimum_support_ratio=0.70,
    support_buffer=0.2,
    max_candidate_attempts=5000
):
    """
    Creates a geometry-aware mixed layer order.

    Rules:
    - Preserve bottom preserve_ratio of layers.
    - Preserve top preserve_ratio of layers.
    - Shuffle middle layers in windows.
    - Accept only shuffled windows that pass support/overlap threshold.
    """
    if not 0 <= preserve_ratio < 0.5:
        raise ValueError("preserve_ratio must be >= 0 and < 0.5")

    if window_size < 2:
        raise ValueError("window_size must be at least 2")

    rng = random.Random(seed)

    layer_ids = [layer["original_layer_id"] for layer in layers]

    layer_by_id = {
        layer["original_layer_id"]: layer
        for layer in layers
    }

    n = len(layer_ids)

    preserve_count = int(round(n * preserve_ratio))

    # Prevent preserving everything for small layer counts.
    preserve_count = min(preserve_count, max(0, (n - 1) // 2))

    bottom_part = layer_ids[:preserve_count]

    if preserve_count > 0:
        middle_part = layer_ids[preserve_count:-preserve_count]
        top_part = layer_ids[-preserve_count:]
    else:
        middle_part = layer_ids[:]
        top_part = []

    mixed_order = []
    mixed_order.extend(bottom_part)

    window_reports = []

    print("\n--- Safe Layer Mixing Info ---")
    print(f"Total valid layers: {n}")
    print(f"Preserve ratio: {preserve_ratio}")
    print(f"Bottom layers preserved: {len(bottom_part)}")
    print(f"Middle layers considered for mixing: {len(middle_part)}")
    print(f"Top layers preserved: {len(top_part)}")
    print(f"Window size: {window_size}")
    print(f"Minimum support ratio: {minimum_support_ratio}")
    print(f"Support buffer: {support_buffer} mm")
    print(f"Seed: {seed}")

    for window_index, start in enumerate(range(0, len(middle_part), window_size), start=1):
        window = middle_part[start:start + window_size]

        previous_layer_id = mixed_order[-1] if mixed_order else None

        is_last_middle_window = start + window_size >= len(middle_part)

        if is_last_middle_window and top_part:
            next_fixed_layer_id = top_part[0]
        else:
            next_fixed_layer_id = None

        selected_window, report = choose_safe_window_order(
            window=window,
            previous_layer_id=previous_layer_id,
            next_fixed_layer_id=next_fixed_layer_id,
            layer_by_id=layer_by_id,
            rng=rng,
            minimum_support_ratio=minimum_support_ratio,
            support_buffer=support_buffer,
            max_candidate_attempts=max_candidate_attempts
        )

        report["window_index"] = window_index
        report["previous_layer_id"] = previous_layer_id
        report["next_fixed_layer_id"] = next_fixed_layer_id

        window_reports.append(report)

        mixed_order.extend(selected_window)

        print(
            f"Window {window_index:>3}: "
            f"{report['status']} | "
            f"{report['original_window']} -> {report['selected_window']} | "
            f"min support = {report['selected_score']['min_support_ratio']:.3f}"
        )

    mixed_order.extend(top_part)

    changed_windows = sum(1 for item in window_reports if item["changed"])

    print("\n--- Mixing Summary ---")
    print(f"Total windows: {len(window_reports)}")
    print(f"Changed windows: {changed_windows}")
    print(f"Unchanged windows: {len(window_reports) - changed_windows}")

    return mixed_order, window_reports


def reconstruct_mixed_stl(
    layers,
    mixed_order,
    z_min,
    layer_height,
    output_stl
):
    """
    Reconstructs the mixed STL by placing source layer polygons
    into the new mixed Z positions.
    """
    layer_by_id = {
        layer["original_layer_id"]: layer
        for layer in layers
    }

    all_extruded_meshes = []
    extrusion_failures = 0

    print("\nReconstructing mixed STL...")

    for mixed_layer_position, original_layer_id in enumerate(mixed_order, start=1):
        source_layer = layer_by_id[original_layer_id]

        target_bottom_z = z_min + (mixed_layer_position - 1) * layer_height
        source_z_mid = source_layer["z_mid"]

        for poly in source_layer["polygons"]:
            try:
                poly = clean_shapely_geometry(poly)

                if poly is None:
                    continue

                extruded = trimesh.creation.extrude_polygon(
                    poly,
                    height=layer_height
                )

                extruded.apply_transform(source_layer["to_3d_transform"])

                z_shift = target_bottom_z - source_z_mid
                extruded.apply_translation([0, 0, z_shift])

                all_extruded_meshes.append(extruded)

            except Exception:
                extrusion_failures += 1

    if not all_extruded_meshes:
        raise RuntimeError("No valid layer geometry was reconstructed.")

    final_mesh = trimesh.util.concatenate(all_extruded_meshes)

    output_stl = Path(output_stl)
    output_stl.parent.mkdir(parents=True, exist_ok=True)

    final_mesh.export(output_stl)

    print("\n--- Reconstruction Summary ---")
    print(f"Extruded mesh pieces: {len(all_extruded_meshes)}")
    print(f"Extrusion failures: {extrusion_failures}")
    print(f"Mixed STL saved to: {output_stl}")

    return final_mesh


def mix_stl_layers(
    input_stl,
    output_stl,
    key_output_json,
    layer_height=0.2,
    preserve_ratio=0.20,
    window_size=5,
    seed=42,
    minimum_support_ratio=0.70,
    support_buffer=0.2,
    max_candidate_attempts=5000
):
    """
    Main function.

    Creates a safer mixed STL and a JSON key.

    The key can later be used by Script 2 to restore the G-code layer order.
    """
    print(f"Loading mesh: {input_stl}")
    mesh = load_as_mesh(input_stl)

    layers, z_min, z_max = extract_layer_cross_sections(
        mesh=mesh,
        layer_height=layer_height
    )

    if len(layers) < 2:
        raise ValueError("Not enough valid sliced layers to shuffle.")

    original_layer_ids = [
        layer["original_layer_id"]
        for layer in layers
    ]

    mixed_order, window_reports = create_safe_mixed_order(
        layers=layers,
        preserve_ratio=preserve_ratio,
        window_size=window_size,
        seed=seed,
        minimum_support_ratio=minimum_support_ratio,
        support_buffer=support_buffer,
        max_candidate_attempts=max_candidate_attempts
    )

    shuffle_summary = build_shuffle_summary(
        original_layer_ids=original_layer_ids,
        mixed_order=mixed_order,
        window_reports=window_reports,
        preserve_ratio=preserve_ratio
    )

    print("\n--- Shuffle Summary ---")
    print(f"Total layers: {shuffle_summary['total_layers']}")
    print(f"Preserved bottom layers: {shuffle_summary['preserved_bottom_count']}")
    print(f"Preserved top layers: {shuffle_summary['preserved_top_count']}")
    print(f"Eligible middle layers: {shuffle_summary['eligible_middle_layer_count']}")
    print(f"Total windows: {shuffle_summary['total_windows']}")
    print(f"Changed windows: {shuffle_summary['changed_windows']}")
    print(f"Layers inside changed windows: {shuffle_summary['layers_in_changed_windows']}")
    print(f"Actual moved layers: {shuffle_summary['actual_moved_layer_count']}")
    print(f"Actual unchanged layers: {shuffle_summary['actual_unchanged_layer_count']}")

    reconstruct_mixed_stl(
        layers=layers,
        mixed_order=mixed_order,
        z_min=z_min,
        layer_height=layer_height,
        output_stl=output_stl
    )

    key = {
        "version": 2,
        "mixing_method": "geometry_aware_window_shuffle",
        "description": (
            "mixed_layer_to_original_layer[i] means mixed layer i+1 "
            "contains geometry from the listed original layer."
        ),
        "input_stl": str(input_stl),
        "output_stl": str(output_stl),
        "layer_height": layer_height,
        "z_min": z_min,
        "z_max": z_max,
        "valid_original_layers": original_layer_ids,
        "mixed_layer_to_original_layer": mixed_order,
        "original_layer_to_mixed_layer": {
            str(original_layer_id): mixed_position
            for mixed_position, original_layer_id in enumerate(mixed_order, start=1)
        },
        "preserve_ratio": preserve_ratio,
        "window_size": window_size,
        "seed": seed,
        "minimum_support_ratio": minimum_support_ratio,
        "support_buffer": support_buffer,
        "max_candidate_attempts": max_candidate_attempts,

        # New summary
        "shuffle_summary": shuffle_summary,

        # Existing detailed window-level report
        "window_reports": window_reports
    }

    key_output_json = Path(key_output_json)
    key_output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(key_output_json, "w") as f:
        json.dump(key, f, indent=2)

    print("\n--- STL Mixing Complete ---")
    print(f"Mixed STL saved to: {output_stl}")
    print(f"Key saved to: {key_output_json}")
    print(f"Total valid layers: {len(original_layer_ids)}")
    print(f"Total mixed layers: {len(mixed_order)}")
    print("\nMixed layer -> Original layer:")
    print(mixed_order)

    return key

def build_shuffle_summary(original_layer_ids, mixed_order, window_reports, preserve_ratio):
    """
    Builds a summary of how many layers/windows were actually shuffled.

    Definitions:
    - eligible_middle_layers: layers inside the non-preserved middle region.
    - layers_in_changed_windows: layers belonging to windows whose order changed.
    - actual_moved_layers: layers whose final mixed position is different
      from their original position.
    """

    total_layers = len(original_layer_ids)

    preserve_count = int(round(total_layers * preserve_ratio))
    preserve_count = min(preserve_count, max(0, (total_layers - 1) // 2))

    preserved_bottom_layer_ids = original_layer_ids[:preserve_count]

    if preserve_count > 0:
        preserved_top_layer_ids = original_layer_ids[-preserve_count:]
        eligible_middle_layer_ids = original_layer_ids[preserve_count:-preserve_count]
    else:
        preserved_top_layer_ids = []
        eligible_middle_layer_ids = original_layer_ids[:]

    original_position_by_layer_id = {
        original_layer_id: original_position
        for original_position, original_layer_id in enumerate(original_layer_ids, start=1)
    }

    mixed_position_by_layer_id = {
        original_layer_id: mixed_position
        for mixed_position, original_layer_id in enumerate(mixed_order, start=1)
    }

    moved_layer_details = []

    for original_layer_id in original_layer_ids:
        original_position = original_position_by_layer_id[original_layer_id]
        mixed_position = mixed_position_by_layer_id[original_layer_id]

        if original_position != mixed_position:
            moved_layer_details.append({
                "original_layer_id": original_layer_id,
                "original_position": original_position,
                "mixed_position": mixed_position
            })

    changed_windows = [
        report for report in window_reports
        if report.get("changed", False)
    ]

    layers_in_changed_windows = sum(
        len(report.get("original_window", []))
        for report in changed_windows
    )

    shuffle_summary = {
        "total_layers": total_layers,

        "preserve_ratio": preserve_ratio,
        "preserved_bottom_count": len(preserved_bottom_layer_ids),
        "preserved_top_count": len(preserved_top_layer_ids),
        "preserved_total_count": len(preserved_bottom_layer_ids) + len(preserved_top_layer_ids),

        "eligible_middle_layer_count": len(eligible_middle_layer_ids),

        "total_windows": len(window_reports),
        "changed_windows": len(changed_windows),
        "unchanged_windows": len(window_reports) - len(changed_windows),

        "layers_in_changed_windows": layers_in_changed_windows,

        "actual_moved_layer_count": len(moved_layer_details),
        "actual_unchanged_layer_count": total_layers - len(moved_layer_details),

        "preserved_bottom_layer_ids": preserved_bottom_layer_ids,
        "preserved_top_layer_ids": preserved_top_layer_ids,

        "actual_moved_layer_ids": [
            item["original_layer_id"]
            for item in moved_layer_details
        ],

        "moved_layer_details": moved_layer_details
    }

    return shuffle_summary
    
    

if __name__ == "__main__":
    # input_stl = "./input_STLs/CustomM16Screw.stl"
    # output_stl = "./output_S2/S2_CustomM16Screw.stl"
    # key_file = "./output_S2_keys/S2_CustomM16Screw_key.json"

    input_stl = "./input_STLs/Test_Artifact.STL"
    output_stl = "./output_S2/S2_Test_Artifact.stl"
    key_file = "./output_S2_keys/S2_Test_Artifact_key.json"

    mix_stl_layers(
        input_stl=input_stl,
        output_stl=output_stl,
        key_output_json=key_file,

        # Must match your slicer layer height later
        layer_height=0.2,

        # Preserve bottom 10% and top 10%
        preserve_ratio=0.10,

        # Shuffle middle layers in local 5-layer windows
        window_size=5,

        # Reproducibility
        seed=42,

        # Safety rule:
        # each upper layer must have at least 70% support from the layer below
        minimum_support_ratio=0.70,

        # Tolerance around lower layer.
        # 0.2 mm is reasonable for 0.4 mm nozzle / 0.2 mm layer height tests.
        support_buffer=0.2,

        # For window_size=5, all 120 permutations are checked.
        max_candidate_attempts=5000
    )