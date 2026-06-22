# Script_2_demix_gcode.py

import json
import re
from pathlib import Path


# Matches Z0.2, Z:0.2, Z .2, etc.
Z_TOKEN_PATTERN = re.compile(
    r'(?<![A-Za-z])([Zz]:?\s*)([-+]?(?:\d+(?:\.\d*)?|\.\d+))'
)


def is_layer_start(line):
    """
    Detects common slicer layer-start markers.

    PrusaSlicer / SuperSlicer:
        ;LAYER_CHANGE

    Cura:
        ;LAYER:0
        ;LAYER:1
    """
    stripped = line.strip()

    if stripped.startswith(";LAYER_CHANGE"):
        return True

    if re.match(r"^;LAYER:\s*\d+", stripped):
        return True

    return False


def split_gcode_into_layers(lines):
    """
    Splits G-code into:
    1. preamble: everything before the first layer marker
    2. layer_blocks: one block per layer
    """
    preamble = []
    layer_blocks = []

    current_block = None

    for line in lines:
        if is_layer_start(line):
            if current_block is not None:
                layer_blocks.append(current_block)

            current_block = [line]
        else:
            if current_block is None:
                preamble.append(line)
            else:
                current_block.append(line)

    if current_block is not None:
        layer_blocks.append(current_block)

    return preamble, layer_blocks


def detect_extrusion_mode(lines):
    """
    Detects extrusion mode:
    M82 = absolute extrusion
    M83 = relative extrusion

    Layer reordering is safest with M83.
    """
    mode = "unknown"

    for line in lines:
        code = line.split(";", 1)[0].strip().upper()

        if re.match(r"^M82\b", code):
            mode = "absolute"

        elif re.match(r"^M83\b", code):
            mode = "relative"

    return mode


def extract_base_z_from_block(block):
    """
    Finds the main Z height of a layer block.

    Priority:
    1. ;Z: comments
    2. minimum Z value found in movement commands

    The minimum is used because G-code may contain Z-hop moves.
    """
    for line in block:
        stripped = line.strip()

        if stripped.startswith(";Z:"):
            match = Z_TOKEN_PATTERN.search(stripped)
            if match:
                return float(match.group(2))

    z_values = []

    for line in block:
        code = line.split(";", 1)[0].strip()

        if code.startswith(("G0", "G1", "G2", "G3")):
            match = Z_TOKEN_PATTERN.search(code)
            if match:
                z_values.append(float(match.group(2)))

    if z_values:
        return min(z_values)

    return None


def format_gcode_number(value):
    """
    Formats float values cleanly for G-code.
    """
    text = f"{value:.5f}".rstrip("0").rstrip(".")

    if text == "-0":
        text = "0"

    return text


def shift_z_values_in_line(line, delta_z):
    """
    Shifts Z values in movement commands and ;Z comments.

    This preserves Z-hop behavior because it applies a delta instead
    of replacing all Z values with one fixed layer height.
    """
    should_modify = (
        line.startswith(("G0", "G1", "G2", "G3"))
        or line.startswith(";Z:")
    )

    if not should_modify:
        return line

    def replace_z(match):
        prefix = match.group(1)
        old_z = float(match.group(2))
        new_z = old_z + delta_z

        if new_z < 0:
            new_z = 0.0

        return f"{prefix}{format_gcode_number(new_z)}"

    return Z_TOKEN_PATTERN.sub(replace_z, line)


def update_layer_comment(line, new_layer_position):
    """
    Updates Cura-style ;LAYER:n comments if present.

    Cura is usually zero-indexed:
        ;LAYER:0
    """
    if re.match(r"^;LAYER:\s*\d+", line.strip()):
        return f";LAYER:{new_layer_position - 1}\n"

    return line


def rewrite_layer_block_z(block, new_layer_position, old_base_z, new_base_z):
    """
    Rewrites a layer block so it moves to the new correct Z position.
    """
    delta_z = new_base_z - old_base_z

    rewritten_block = []

    for line in block:
        line = update_layer_comment(line, new_layer_position)
        line = shift_z_values_in_line(line, delta_z)
        rewritten_block.append(line)

    return rewritten_block


def split_postamble_from_last_layer(last_block):
    """
    Separates end G-code from the last layer block when possible.

    This prevents shutdown commands from accidentally moving with a layer.
    """
    end_patterns = [
        r"^\s*;\s*END",
        r"^\s*;\s*END GCODE",
        r"^\s*;\s*filament end gcode",
        r"^\s*M104\s+S0",
        r"^\s*M140\s+S0",
        r"^\s*M107\b",
        r"^\s*M84\b",
        r"^\s*END_PRINT\b",
    ]

    compiled_patterns = [
        re.compile(pattern, re.IGNORECASE)
        for pattern in end_patterns
    ]

    for i, line in enumerate(last_block):
        if i < 5:
            continue

        for pattern in compiled_patterns:
            if pattern.match(line):
                layer_part = last_block[:i]
                postamble = last_block[i:]
                return layer_part, postamble

    return last_block, []


def load_mixing_key(key_json):
    """
    Loads the key generated by Script 1.
    """
    with open(key_json, "r") as f:
        key = json.load(f)

    if "mixed_layer_to_original_layer" not in key:
        raise KeyError(
            "Key file does not contain 'mixed_layer_to_original_layer'. "
            "Make sure this is the JSON key generated by Script 1."
        )

    mixed_to_original = [
        int(x) for x in key["mixed_layer_to_original_layer"]
    ]

    if len(mixed_to_original) < 2:
        raise ValueError("Key does not contain enough layers to reorder.")

    return key, mixed_to_original


def build_reorder_plan(mixed_to_original):
    """
    Builds the reverse mapping.

    Input:
        mixed_to_original[0] = original layer contained in mixed layer 1

    Output:
        original_to_mixed[original_layer] = mixed layer position
    """
    original_to_mixed = {}

    for mixed_position, original_layer_id in enumerate(mixed_to_original, start=1):
        original_to_mixed[original_layer_id] = mixed_position

    original_layers_sorted = sorted(mixed_to_original)

    return original_to_mixed, original_layers_sorted


def demix_gcode_layers(
    input_gcode,
    output_gcode,
    key_json,
    require_relative_extrusion=True,
    write_report=True
):
    """
    Reorders mixed G-code layers back to the original layer order.

    Requirements:
    - G-code must be generated from the mixed STL produced by Script 1.
    - Slicer should use the same fixed layer height.
    - Adaptive layer height should be disabled.
    - Supports, raft, and other extra geometry should be disabled.
    - Relative extrusion mode M83 is strongly recommended.
    """
    print(f"Loading key: {key_json}")
    key, mixed_to_original = load_mixing_key(key_json)

    original_to_mixed, original_layers_sorted = build_reorder_plan(
        mixed_to_original
    )

    print(f"Loading mixed G-code: {input_gcode}")

    with open(input_gcode, "r", errors="ignore") as f:
        lines = f.readlines()

    preamble, layer_blocks = split_gcode_into_layers(lines)

    if not layer_blocks:
        raise ValueError(
            "No layer blocks found in G-code. "
            "Expected markers like ';LAYER_CHANGE' or ';LAYER:0'."
        )

    # Try to separate end G-code from the final layer block.
    layer_blocks[-1], postamble = split_postamble_from_last_layer(
        layer_blocks[-1]
    )

    extrusion_mode = detect_extrusion_mode(preamble)

    print("\n--- G-code Info ---")
    print(f"Detected extrusion mode: {extrusion_mode}")
    print(f"Layer blocks found in G-code: {len(layer_blocks)}")
    print(f"Layer entries found in key: {len(mixed_to_original)}")

    if require_relative_extrusion and extrusion_mode != "relative":
        raise RuntimeError(
            f"Extrusion mode is '{extrusion_mode}', not relative.\n"
            "Layer reordering is safest with relative extrusion mode M83.\n"
            "In your slicer, enable relative extrusion mode and regenerate the mixed G-code.\n"
            "Or set require_relative_extrusion=False only if you know the G-code is safe."
        )

    expected_layers = len(mixed_to_original)
    actual_layers = len(layer_blocks)

    if actual_layers != expected_layers:
        raise ValueError(
            "Layer count mismatch.\n"
            f"Key expects {expected_layers} layers.\n"
            f"G-code contains {actual_layers} layer blocks.\n\n"
            "Common causes:\n"
            "1. Slicer layer height does not match Script 1 layer_height.\n"
            "2. Adaptive layer height is enabled.\n"
            "3. Support, raft, or extra generated geometry is enabled.\n"
            "4. The G-code was not generated from the mixed STL created by this key."
        )

    base_z_by_mixed_position = []

    for mixed_position, block in enumerate(layer_blocks, start=1):
        base_z = extract_base_z_from_block(block)

        if base_z is None:
            raise ValueError(
                f"Could not detect Z height for mixed layer {mixed_position}."
            )

        base_z_by_mixed_position.append(base_z)

    output_lines = []
    output_lines.extend(preamble)

    reorder_report = []

    print("\n--- Reordering Plan ---")

    for new_output_position, original_layer_id in enumerate(
        original_layers_sorted,
        start=1
    ):
        mixed_position = original_to_mixed[original_layer_id]

        old_block = layer_blocks[mixed_position - 1]

        old_base_z = base_z_by_mixed_position[mixed_position - 1]
        new_base_z = base_z_by_mixed_position[new_output_position - 1]

        rewritten_block = rewrite_layer_block_z(
            block=old_block,
            new_layer_position=new_output_position,
            old_base_z=old_base_z,
            new_base_z=new_base_z
        )

        output_lines.extend(rewritten_block)

        report_row = {
            "output_layer_position": new_output_position,
            "original_layer_id": original_layer_id,
            "source_mixed_layer_position": mixed_position,
            "old_z": old_base_z,
            "new_z": new_base_z,
            "z_delta": new_base_z - old_base_z
        }

        reorder_report.append(report_row)

        print(
            f"Output layer {new_output_position:>4} "
            f"= original layer {original_layer_id:>4} "
            f"from mixed layer {mixed_position:>4} "
            f"| Z {old_base_z:.3f} -> {new_base_z:.3f}"
        )

    output_lines.extend(postamble)

    output_gcode = Path(output_gcode)
    output_gcode.parent.mkdir(parents=True, exist_ok=True)

    with open(output_gcode, "w") as f:
        f.writelines(output_lines)

    print("\n--- G-code Demixing Complete ---")
    print(f"Restored G-code saved to: {output_gcode}")

    if write_report:
        report_path = output_gcode.with_suffix(".demix_report.json")

        report_data = {
            "input_gcode": str(input_gcode),
            "output_gcode": str(output_gcode),
            "key_json": str(key_json),
            "extrusion_mode": extrusion_mode,
            "layer_count": len(layer_blocks),
            "script_1_key_summary": {
                "layer_height": key.get("layer_height"),
                "preserve_ratio": key.get("preserve_ratio"),
                "window_size": key.get("window_size"),
                "seed": key.get("seed")
            },
            "reorder_report": reorder_report
        }

        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=2)

        print(f"Demix report saved to: {report_path}")


if __name__ == "__main__":
    # input_gcode_file = "./gcode_files/S2_Cube_30_30_6_PLA_ENDER3.gcode"
    # output_gcode_file = "./output_G2/G2_Cube_30_30_6_PLA_ENDER3.gcode"
    # key_file = "./output_S2_keys/S2_Cube_30_30_6_key.json"
    
    input_gcode_file = "./input_G2/G2_Bunny_Supports_MeshMixer_PLA_ENDER3.gcode"
    output_gcode_file = "./output_G1/G1_Bunny_Supports_MeshMixer_PLA_ENDER3.gcode"
    key_file = "./output_S2_keys/S2_Bunny_Supports_MeshMixer_key.json"

    demix_gcode_layers(
        input_gcode=input_gcode_file,
        output_gcode=output_gcode_file,
        key_json=key_file,
        require_relative_extrusion=True,
        write_report=True
    )