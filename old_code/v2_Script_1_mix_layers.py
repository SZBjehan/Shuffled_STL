# mix_stl_layers.py

import json
import random
from pathlib import Path

import numpy as np
import trimesh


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


# def create_mixed_order(layer_ids, preserve_first_n=0, preserve_last_n=0, seed=None):
#     """
#     Creates a shuffled layer order.

#     Example:
#     layer_ids = [1, 2, 3, 4, 5]
#     output could be [3, 1, 5, 2, 4]

#     Meaning:
#     mixed layer 1 contains original layer 3
#     mixed layer 2 contains original layer 1
#     etc.
#     """
#     if seed is not None:
#         random.seed(seed)

#     n = len(layer_ids)

#     if preserve_first_n + preserve_last_n > n:
#         raise ValueError("preserve_first_n + preserve_last_n cannot exceed total layers.")

#     first_part = layer_ids[:preserve_first_n]

#     if preserve_last_n > 0:
#         middle_part = layer_ids[preserve_first_n:-preserve_last_n]
#         last_part = layer_ids[-preserve_last_n:]
#     else:
#         middle_part = layer_ids[preserve_first_n:]
#         last_part = []

#     random.shuffle(middle_part)

#     return first_part + middle_part + last_part

def create_mixed_order(
    layer_ids,
    preserve_ratio=0.20,
    window_size=5,
    seed=42
):
    """
    Creates a reproducible controlled shuffle.

    Rules:
    - Preserve bottom preserve_ratio of layers unchanged.
    - Preserve top preserve_ratio of layers unchanged.
    - Shuffle only the middle layers.
    - Middle layers are shuffled locally in windows.

    Example:
        preserve_ratio = 0.20 means:
            bottom 20% unchanged
            middle 60% shuffled
            top 20% unchanged

        window_size = 5 means:
            shuffle every 5-layer block independently.
    """

    if not 0 <= preserve_ratio < 0.5:
        raise ValueError("preserve_ratio must be >= 0 and < 0.5")

    if window_size < 2:
        raise ValueError("window_size must be at least 2")

    rng = random.Random(seed)

    n = len(layer_ids)

    preserve_count = int(round(n * preserve_ratio))

    bottom_part = layer_ids[:preserve_count]
    top_part = layer_ids[n - preserve_count:] if preserve_count > 0 else []

    middle_part = layer_ids[preserve_count:n - preserve_count]

    mixed_middle = []

    for start in range(0, len(middle_part), window_size):
        window = middle_part[start:start + window_size]

        # Shuffle copy of this local window
        shuffled_window = window[:]
        rng.shuffle(shuffled_window)

        mixed_middle.extend(shuffled_window)

    mixed_order = bottom_part + mixed_middle + top_part

    print("\n--- Controlled Layer Mixing Info ---")
    print(f"Total layers: {n}")
    print(f"Preserve ratio: {preserve_ratio}")
    print(f"Bottom layers preserved: {len(bottom_part)}")
    print(f"Top layers preserved: {len(top_part)}")
    print(f"Middle layers shuffled: {len(middle_part)}")
    print(f"Window size: {window_size}")
    print(f"Seed: {seed}")

    return mixed_order

def extract_layer_cross_sections(mesh, layer_height):
    """
    Slices the STL into layer cross-sections.
    Returns only non-empty layers.

    Robust version:
    - Uses to_2D() if available
    - Falls back to to_planar()
    - Uses polygons_full first
    - Falls back to polygons_closed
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
            # New Trimesh method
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
            try:
                if poly.is_empty:
                    continue

                if not poly.is_valid:
                    poly = poly.buffer(0)

                if poly.is_empty:
                    continue

                clean_polygons.append(poly)

            except Exception:
                continue

        if not clean_polygons:
            empty_sections += 1
            continue

        layers.append({
            "original_layer_id": original_layer_id,
            "z_mid": float(z_mid),
            "to_3d_transform": to_3d_transform,
            "polygons": clean_polygons
        })

    print("\n--- Slicing Debug Summary ---")
    print(f"Valid layers extracted: {len(layers)}")
    print(f"Empty sections: {empty_sections}")
    print(f"2D conversion failures: {failed_sections}")
    print(f"Polygon extraction failures: {polygon_failures}")

    return layers, float(z_min), float(z_max)

def mix_stl_layers(
    input_stl,
    output_stl,
    key_output_json,
    layer_height=0.2,
    preserve_ratio=0.20,
    window_size=5,
    seed=42
):
    """
    Creates a new STL where layer cross-sections are randomly reassigned
    to different Z positions.

    The JSON key stores the mapping needed to undo the shuffle later.
    """
    print(f"Loading mesh: {input_stl}")
    mesh = load_as_mesh(input_stl)

    layers, z_min, z_max = extract_layer_cross_sections(mesh, layer_height)

    if len(layers) < 2:
        raise ValueError("Not enough valid sliced layers to shuffle.")

    original_layer_ids = [layer["original_layer_id"] for layer in layers]

    mixed_order = create_mixed_order(
        original_layer_ids,
        preserve_ratio=preserve_ratio,
        window_size=window_size,
        seed=seed
    )

    layer_by_id = {
        layer["original_layer_id"]: layer
        for layer in layers
    }

    all_extruded_meshes = []

    print("Reconstructing mixed STL...")

    for mixed_layer_position, original_layer_id in enumerate(mixed_order, start=1):
        source_layer = layer_by_id[original_layer_id]

        target_bottom_z = z_min + (mixed_layer_position - 1) * layer_height
        source_z_mid = source_layer["z_mid"]

        for poly in source_layer["polygons"]:
            try:
                if poly.is_empty:
                    continue

                if not poly.is_valid:
                    poly = poly.buffer(0)

                extruded = trimesh.creation.extrude_polygon(
                    poly,
                    height=layer_height
                )

                extruded.apply_transform(source_layer["to_3d_transform"])

                z_shift = target_bottom_z - source_z_mid
                extruded.apply_translation([0, 0, z_shift])

                all_extruded_meshes.append(extruded)

            except Exception:
                pass

    if not all_extruded_meshes:
        raise RuntimeError("No valid layer geometry was reconstructed.")

    final_mesh = trimesh.util.concatenate(all_extruded_meshes)

    output_stl = Path(output_stl)
    output_stl.parent.mkdir(parents=True, exist_ok=True)
    final_mesh.export(output_stl)

    key = {
        "version": 1,
        "description": (
            "mixed_layer_to_original_layer[i] means: "
            "mixed G-code/STL layer i+1 contains geometry from this original STL layer."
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
        "seed": seed
    }

    key_output_json = Path(key_output_json)
    key_output_json.parent.mkdir(parents=True, exist_ok=True)

    with open(key_output_json, "w") as f:
        json.dump(key, f, indent=2)

    print("\n--- STL Mixing Complete ---")
    print(f"Mixed STL saved to: {output_stl}")
    print(f"Key saved to: {key_output_json}")
    print(f"Total valid layers mixed: {len(mixed_order)}")
    print("Mixed layer → Original layer:")
    print(mixed_order)

    return key


if __name__ == "__main__":
    # input_stl = "./input_STLs/Bunny_Supports_MeshMixer.stl"
    # output_stl = "./output_S2/S2_Bunny_Supports_MeshMixer.stl"
    # key_file = "./output_S2_keys/S2_Bunny_Supports_MeshMixer_key.json"

    # input_stl = "./input_STLs/Cube_30_30_6.stl"
    # output_stl = "./output_S2/S2_Cube_30_30_6.stl"
    # key_file = "./output_S2_keys/S2_Cube_30_30_6_key.json"

    input_stl = "./input_STLs/CustomM16Screw.stl"
    output_stl = "./output_S2/S2_CustomM16Screw.stl"
    key_file = "./output_S2_keys/S2_CustomM16Screw_key.json"


    mix_stl_layers(
        input_stl=input_stl,
        output_stl=output_stl,
        key_output_json=key_file,
        layer_height=0.2,
        preserve_ratio=0.20,
        window_size=5,
        seed=42
    )