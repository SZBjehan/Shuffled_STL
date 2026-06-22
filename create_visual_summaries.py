#!/usr/bin/env python3

import csv
import html
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
GCODE_ROOT = ROOT / "evaluate_gcode_output"
STL_ROOT = ROOT / "evaluate_stl_output"


def safe_float(value, default=math.nan):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def pct_text(value):
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):.2f}%"


def mm_text(value):
    if value is None or not math.isfinite(float(value)):
        return "n/a"
    return f"{float(value):,.2f} mm"


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def read_csv_rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def load_case_summaries(root):
    cases = []
    for summary_path in sorted(root.glob("*/reports/summary.json")):
        case_dir = summary_path.parents[1]
        with summary_path.open() as f:
            data = json.load(f)
        layer_path = case_dir / "reports" / "layerwise.csv"
        cases.append(
            {
                "case": case_dir.name,
                "case_dir": case_dir,
                "summary_path": summary_path,
                "layer_path": layer_path if layer_path.exists() else None,
                "summary": data,
            }
        )
    return cases


def case_label(case_name, max_len=26):
    label = case_name.split("__vs__")[0]
    label = label.replace("_PLA_ENDER3", "").replace("_", " ")
    if len(label) > max_len:
        return label[: max_len - 1] + "."
    return label


def style_axis(ax):
    ax.grid(True, axis="x", color="#e8ecf2", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def add_bar_labels(ax, values, fmt="{:.1f}", offset=0.5):
    for idx, value in enumerate(values):
        if not math.isfinite(value):
            continue
        x = value + offset if value >= 0 else value - offset
        ha = "left" if value >= 0 else "right"
        ax.text(x, idx, fmt.format(value), va="center", ha=ha, fontsize=8)


def binned_layer_values(rows, column, bins=50, invert=False):
    values = []
    for row in rows:
        value = safe_float(row.get(column))
        if math.isfinite(value):
            values.append(value)
    if not values:
        return np.full(bins, np.nan)
    if invert:
        values = [100.0 - v for v in values]
    result = np.full(bins, np.nan)
    for bin_index in range(bins):
        start = int(round(bin_index * len(values) / bins))
        end = int(round((bin_index + 1) * len(values) / bins))
        segment = values[start:end] or values[start : start + 1]
        if segment:
            result[bin_index] = float(np.nanmean(segment))
    return result


def make_metric_heatmap(path, labels, metrics, matrix, title, cbar_label):
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.55 * len(labels) + 1.6)))
    im = ax.imshow(matrix, aspect="auto", cmap="magma")
    ax.set_title(title, fontsize=15, weight="bold", pad=16)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=30, ha="right", fontsize=9)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            if math.isfinite(value):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, shrink=0.86)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_layer_heatmap(path, labels, matrix, title, cbar_label, cmap="inferno"):
    fig, ax = plt.subplots(figsize=(12, max(4.5, 0.55 * len(labels) + 1.6)))
    im = ax.imshow(matrix, aspect="auto", cmap=cmap, interpolation="nearest")
    ax.set_title(title, fontsize=15, weight="bold", pad=16)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Normalized build height")
    ticks = np.linspace(0, matrix.shape[1] - 1, 6)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(t)}%" for t in np.linspace(0, 100, 6)])
    cbar = fig.colorbar(im, ax=ax, shrink=0.86)
    cbar.set_label(cbar_label)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def write_html_dashboard(path, title, intro, rows, image_names, table_columns):
    cards = []
    for image_name in image_names:
        cards.append(
            f'<section class="card"><h2>{html.escape(Path(image_name).stem.replace("_", " ").title())}</h2>'
            f'<img src="{html.escape(image_name)}" alt="{html.escape(image_name)}"></section>'
        )

    header = "".join(f"<th>{html.escape(col)}</th>" for col, _ in table_columns)
    body_rows = []
    for row in rows:
        cells = "".join(
            f"<td>{html.escape(formatter(row))}</td>" for _, formatter in table_columns
        )
        body_rows.append(f"<tr>{cells}</tr>")

    path.write_text(
        f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
:root {{
  color-scheme: light;
  --bg: #f6f8fb;
  --ink: #18212f;
  --muted: #687385;
  --line: #dce3ee;
  --panel: #ffffff;
  --accent: #155eef;
}}
body {{
  margin: 0;
  font: 14px/1.45 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  color: var(--ink);
  background: var(--bg);
}}
main {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 28px;
}}
h1 {{
  margin: 0 0 8px;
  font-size: 30px;
}}
p {{
  color: var(--muted);
  margin: 0 0 22px;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 18px;
}}
.card {{
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  padding: 16px;
  box-shadow: 0 1px 2px rgba(18, 28, 45, 0.05);
}}
.card h2 {{
  font-size: 16px;
  margin: 0 0 12px;
}}
img {{
  display: block;
  width: 100%;
  height: auto;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 8px;
  overflow: hidden;
}}
th, td {{
  padding: 9px 10px;
  border-bottom: 1px solid var(--line);
  text-align: right;
  white-space: nowrap;
}}
th:first-child, td:first-child {{
  text-align: left;
}}
th {{
  color: var(--muted);
  font-size: 12px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}}
</style>
</head>
<body>
<main>
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(intro)}</p>
  <div class="grid">
    {''.join(cards)}
  </div>
  <section class="card" style="margin-top:18px; overflow:auto;">
    <h2>Summary Table</h2>
    <table><thead><tr>{header}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>
  </section>
</main>
</body>
</html>
""",
        encoding="utf-8",
    )


def summarize_gcode():
    out_dir = GCODE_ROOT / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_case_summaries(GCODE_ROOT)
    rows = []
    layer_matrix = []

    for case in cases:
        data = case["summary"]
        layer = data.get("layerwise_summary", {})
        material = data.get("global_material_summary", {})
        global_iou = data.get("global_toolpath_iou", {})
        rows.append(
            {
                "case": case["case"],
                "label": case_label(case["case"]),
                "global_toolpath_iou_percent": safe_float(global_iou.get("global_rasterized_toolpath_iou_percent")),
                "mean_toolpath_iou_percent": safe_float(layer.get("mean_toolpath_iou_percent")),
                "min_toolpath_iou_percent": safe_float(layer.get("min_toolpath_iou_percent")),
                "worst_layer_z_mm": safe_float(layer.get("worst_layer_z_a_mm")),
                "a_total_extrusion_amount_mm": safe_float(material.get("a_total_extrusion_amount_mm")),
                "b_total_extrusion_amount_mm": safe_float(material.get("b_total_extrusion_amount_mm")),
                "total_extrusion_amount_change_percent": safe_float(material.get("total_extrusion_amount_change_percent")),
                "a_total_extrusion_path_length_mm": safe_float(material.get("a_total_extrusion_path_length_mm")),
                "b_total_extrusion_path_length_mm": safe_float(material.get("b_total_extrusion_path_length_mm")),
                "total_extrusion_path_length_change_percent": safe_float(material.get("total_extrusion_path_length_change_percent")),
                "total_travel_distance_change_percent": safe_float(material.get("total_travel_distance_change_percent")),
                "total_retraction_amount_change_percent": safe_float(material.get("total_retraction_amount_change_percent")),
                "total_retraction_count_difference": safe_float(material.get("total_retraction_count_difference")),
            }
        )
        if case["layer_path"]:
            layer_rows = read_csv_rows(case["layer_path"])
            layer_matrix.append(binned_layer_values(layer_rows, "toolpath_iou_percent", invert=True))

    rows.sort(key=lambda row: row["label"])
    label_order = [row["label"] for row in rows]

    fieldnames = [
        "case",
        "global_toolpath_iou_percent",
        "mean_toolpath_iou_percent",
        "min_toolpath_iou_percent",
        "worst_layer_z_mm",
        "a_total_extrusion_amount_mm",
        "b_total_extrusion_amount_mm",
        "total_extrusion_amount_change_percent",
        "a_total_extrusion_path_length_mm",
        "b_total_extrusion_path_length_mm",
        "total_extrusion_path_length_change_percent",
        "total_travel_distance_change_percent",
        "total_retraction_amount_change_percent",
        "total_retraction_count_difference",
    ]
    write_csv(out_dir / "gcode_summary.csv", rows, fieldnames)
    write_csv(
        out_dir / "material_usage_summary.csv",
        rows,
        [
            "case",
            "a_total_extrusion_amount_mm",
            "b_total_extrusion_amount_mm",
            "total_extrusion_amount_change_percent",
            "a_total_extrusion_path_length_mm",
            "b_total_extrusion_path_length_mm",
            "total_extrusion_path_length_change_percent",
            "total_retraction_amount_change_percent",
            "total_retraction_count_difference",
        ],
    )

    labels = [row["label"] for row in rows]
    y = np.arange(len(rows))
    mean_iou = np.array([row["mean_toolpath_iou_percent"] for row in rows])
    min_iou = np.array([row["min_toolpath_iou_percent"] for row in rows])
    extrusion_change = np.array([row["total_extrusion_amount_change_percent"] for row in rows])
    path_change = np.array([row["total_extrusion_path_length_change_percent"] for row in rows])
    retraction_change = np.array([row["total_retraction_amount_change_percent"] for row in rows])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle("G-code Change Summary", fontsize=18, weight="bold")
    axes = axes.ravel()
    axes[0].barh(y, 100 - mean_iou, color="#ef4444")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_title("Average Toolpath Change (100 - IoU)")
    axes[0].set_xlabel("Percent changed")
    add_bar_labels(axes[0], 100 - mean_iou, "{:.2f}", offset=0.08)
    style_axis(axes[0])

    axes[1].barh(y, 100 - min_iou, color="#f97316")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].set_title("Worst Layer Change (100 - min IoU)")
    axes[1].set_xlabel("Percent changed")
    add_bar_labels(axes[1], 100 - min_iou, "{:.2f}", offset=0.08)
    style_axis(axes[1])

    axes[2].barh(y, extrusion_change, color=np.where(extrusion_change >= 0, "#0ea5e9", "#64748b"))
    axes[2].axvline(0, color="#111827", linewidth=0.8)
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(labels)
    axes[2].set_title("Material Usage Change")
    axes[2].set_xlabel("Extrusion amount change (%)")
    add_bar_labels(axes[2], extrusion_change, "{:.2f}", offset=0.08)
    style_axis(axes[2])

    axes[3].barh(y - 0.18, path_change, height=0.35, label="Path length", color="#22c55e")
    axes[3].barh(y + 0.18, retraction_change, height=0.35, label="Retraction amount", color="#a855f7")
    axes[3].axvline(0, color="#111827", linewidth=0.8)
    axes[3].set_yticks(y)
    axes[3].set_yticklabels(labels)
    axes[3].set_title("Secondary Material/Movement Changes")
    axes[3].set_xlabel("Change (%)")
    axes[3].legend(frameon=False)
    style_axis(axes[3])
    fig.tight_layout()
    fig.savefig(out_dir / "visual_summary.png", dpi=180)
    plt.close(fig)

    heat_metrics = [
        "Avg change",
        "Worst change",
        "Extrusion %",
        "Path %",
        "Travel %",
        "Retract %",
    ]
    heat = np.array(
        [
            [
                100 - row["mean_toolpath_iou_percent"],
                100 - row["min_toolpath_iou_percent"],
                abs(row["total_extrusion_amount_change_percent"]),
                abs(row["total_extrusion_path_length_change_percent"]),
                abs(row["total_travel_distance_change_percent"]),
                abs(row["total_retraction_amount_change_percent"]),
            ]
            for row in rows
        ],
        dtype=float,
    )
    make_metric_heatmap(
        out_dir / "change_heatmap.png",
        labels,
        heat_metrics,
        heat,
        "G-code Change Heatmap",
        "Absolute percent change",
    )

    if layer_matrix:
        matrix_by_label = {case_label(case["case"]): matrix for case, matrix in zip(cases, layer_matrix)}
        ordered_matrix = np.vstack([matrix_by_label[label] for label in label_order])
        make_layer_heatmap(
            out_dir / "layer_change_heatmap.png",
            label_order,
            ordered_matrix,
            "G-code Layer-by-Layer Change Heatmap",
            "100 - toolpath IoU (%)",
        )

    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.55 * len(rows) + 1.5)))
    a = np.array([row["a_total_extrusion_amount_mm"] for row in rows])
    b = np.array([row["b_total_extrusion_amount_mm"] for row in rows])
    ax.barh(y - 0.18, a, height=0.35, label="Ground truth", color="#94a3b8")
    ax.barh(y + 0.18, b, height=0.35, label="Generated G1", color="#155eef")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title("Material Usage Difference", fontsize=15, weight="bold")
    ax.set_xlabel("Total extrusion amount (mm)")
    ax.legend(frameon=False)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "material_usage_difference.png", dpi=180)
    plt.close(fig)

    write_html_dashboard(
        out_dir / "dashboard.html",
        "G-code Visual Summary",
        "Aggregated toolpath overlap and material usage differences across all generated G-code comparisons.",
        rows,
        [
            "visual_summary.png",
            "change_heatmap.png",
            "layer_change_heatmap.png",
            "material_usage_difference.png",
        ],
        [
            ("Case", lambda r: r["label"]),
            ("Mean IoU", lambda r: pct_text(r["mean_toolpath_iou_percent"])),
            ("Min IoU", lambda r: pct_text(r["min_toolpath_iou_percent"])),
            ("Extrusion Change", lambda r: pct_text(r["total_extrusion_amount_change_percent"])),
            ("A Extrusion", lambda r: mm_text(r["a_total_extrusion_amount_mm"])),
            ("B Extrusion", lambda r: mm_text(r["b_total_extrusion_amount_mm"])),
            ("Retract Change", lambda r: pct_text(r["total_retraction_amount_change_percent"])),
        ],
    )

    best = max(rows, key=lambda row: row["mean_toolpath_iou_percent"])
    worst = min(rows, key=lambda row: row["mean_toolpath_iou_percent"])
    material = max(rows, key=lambda row: abs(row["total_extrusion_amount_change_percent"]))
    (out_dir / "README.md").write_text(
        f"""# G-code Visual Summary

Generated from `{GCODE_ROOT.relative_to(ROOT)}`.

## Main findings

- Best average toolpath match: **{best['label']}** at {pct_text(best['mean_toolpath_iou_percent'])} mean IoU.
- Largest average toolpath change: **{worst['label']}** at {pct_text(worst['mean_toolpath_iou_percent'])} mean IoU.
- Largest material usage delta: **{material['label']}** at {pct_text(material['total_extrusion_amount_change_percent'])} total extrusion change.

## Files

- `dashboard.html` - visual report with all plots and a compact table.
- `visual_summary.png` - main four-panel overview.
- `change_heatmap.png` - cross-case heatmap of change metrics.
- `layer_change_heatmap.png` - normalized build-height heatmap for where layer changes happen.
- `material_usage_difference.png` - ground-truth vs generated total extrusion.
- `gcode_summary.csv` and `material_usage_summary.csv` - source tables for the plots.
""",
        encoding="utf-8",
    )


def summarize_stl():
    out_dir = STL_ROOT / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = load_case_summaries(STL_ROOT)
    rows = []
    layer_matrix = []

    for case in cases:
        data = case["summary"]
        layer = data.get("layerwise_2d_iou_summary", {})
        global_iou = data.get("global_iou_from_layers", {})
        mesh = data.get("mesh_info", {})
        align = data.get("alignment_check", {})
        volume_a = safe_float(mesh.get("mesh_a_volume_mm3"))
        volume_b = safe_float(mesh.get("mesh_b_volume_mm3"))
        volume_change = ((volume_b - volume_a) / volume_a * 100.0) if volume_a else math.nan
        rows.append(
            {
                "case": case["case"],
                "label": case_label(case["case"]),
                "design_match_percent": safe_float(global_iou.get("design_match_percent")),
                "mean_layer_iou_percent": safe_float(layer.get("mean_layer_iou_percent")),
                "min_layer_iou_percent": safe_float(layer.get("min_layer_iou_percent")),
                "worst_layer_z_mm": safe_float(layer.get("worst_layer_z_mm")),
                "missing_from_b_relative_to_a_percent": safe_float(global_iou.get("missing_from_b_relative_to_a_percent")),
                "extra_in_b_relative_to_b_percent": safe_float(global_iou.get("extra_in_b_relative_to_b_percent")),
                "mesh_a_volume_mm3": volume_a,
                "mesh_b_volume_mm3": volume_b,
                "volume_change_percent": volume_change,
                "centroid_distance_mm": safe_float(align.get("centroid_distance_mm")),
                "extent_difference_percent": safe_float(align.get("extent_difference_percent")),
                "needs_alignment": bool(align.get("needs_alignment")),
            }
        )
        if case["layer_path"]:
            layer_rows = read_csv_rows(case["layer_path"])
            layer_matrix.append(binned_layer_values(layer_rows, "layer_iou_percent", invert=True))

    rows.sort(key=lambda row: row["label"])
    label_order = [row["label"] for row in rows]

    fieldnames = [
        "case",
        "design_match_percent",
        "mean_layer_iou_percent",
        "min_layer_iou_percent",
        "worst_layer_z_mm",
        "missing_from_b_relative_to_a_percent",
        "extra_in_b_relative_to_b_percent",
        "mesh_a_volume_mm3",
        "mesh_b_volume_mm3",
        "volume_change_percent",
        "centroid_distance_mm",
        "extent_difference_percent",
        "needs_alignment",
    ]
    write_csv(out_dir / "stl_summary.csv", rows, fieldnames)

    labels = [row["label"] for row in rows]
    y = np.arange(len(rows))
    design_iou = np.array([row["design_match_percent"] for row in rows])
    mean_iou = np.array([row["mean_layer_iou_percent"] for row in rows])
    min_iou = np.array([row["min_layer_iou_percent"] for row in rows])
    missing = np.array([row["missing_from_b_relative_to_a_percent"] for row in rows])
    extra = np.array([row["extra_in_b_relative_to_b_percent"] for row in rows])
    centroid = np.array([row["centroid_distance_mm"] for row in rows])

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("STL Geometry Change Summary", fontsize=18, weight="bold")
    axes = axes.ravel()
    axes[0].barh(y, 100 - design_iou, color="#ef4444")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    axes[0].set_title("Global Design Change (100 - IoU)")
    axes[0].set_xlabel("Percent changed")
    add_bar_labels(axes[0], 100 - design_iou, "{:.2f}", offset=0.08)
    style_axis(axes[0])

    axes[1].barh(y, 100 - min_iou, color="#f97316")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(labels)
    axes[1].set_title("Worst Layer Change (100 - min IoU)")
    axes[1].set_xlabel("Percent changed")
    add_bar_labels(axes[1], 100 - min_iou, "{:.2f}", offset=0.08)
    style_axis(axes[1])

    axes[2].barh(y - 0.18, missing, height=0.35, label="Missing from generated", color="#dc2626")
    axes[2].barh(y + 0.18, extra, height=0.35, label="Extra in generated", color="#2563eb")
    axes[2].set_yticks(y)
    axes[2].set_yticklabels(labels)
    axes[2].set_title("Missing vs Extra Geometry")
    axes[2].set_xlabel("Percent")
    axes[2].legend(frameon=False)
    style_axis(axes[2])

    axes[3].barh(y, centroid, color="#a855f7")
    axes[3].set_yticks(y)
    axes[3].set_yticklabels(labels)
    axes[3].set_title("Centroid Drift")
    axes[3].set_xlabel("Distance (mm)")
    add_bar_labels(axes[3], centroid, "{:.2f}", offset=0.02)
    style_axis(axes[3])
    fig.tight_layout()
    fig.savefig(out_dir / "visual_summary.png", dpi=180)
    plt.close(fig)

    heat_metrics = [
        "Global change",
        "Avg layer change",
        "Worst change",
        "Missing %",
        "Extra %",
        "Volume %",
        "Centroid mm",
    ]
    heat = np.array(
        [
            [
                100 - row["design_match_percent"],
                100 - row["mean_layer_iou_percent"],
                100 - row["min_layer_iou_percent"],
                row["missing_from_b_relative_to_a_percent"],
                row["extra_in_b_relative_to_b_percent"],
                abs(row["volume_change_percent"]),
                row["centroid_distance_mm"],
            ]
            for row in rows
        ],
        dtype=float,
    )
    make_metric_heatmap(
        out_dir / "change_heatmap.png",
        labels,
        heat_metrics,
        heat,
        "STL Geometry Change Heatmap",
        "Change magnitude",
    )

    if layer_matrix:
        matrix_by_label = {case_label(case["case"]): matrix for case, matrix in zip(cases, layer_matrix)}
        ordered_matrix = np.vstack([matrix_by_label[label] for label in label_order])
        make_layer_heatmap(
            out_dir / "layer_change_heatmap.png",
            label_order,
            ordered_matrix,
            "STL Layer-by-Layer Geometry Change Heatmap",
            "100 - layer IoU (%)",
        )

    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.55 * len(rows) + 1.5)))
    volume_change = np.array([row["volume_change_percent"] for row in rows])
    ax.barh(y, volume_change, color=np.where(volume_change >= 0, "#0ea5e9", "#64748b"))
    ax.axvline(0, color="#111827", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_title("STL Volume Difference", fontsize=15, weight="bold")
    ax.set_xlabel("Volume change (%)")
    add_bar_labels(ax, volume_change, "{:.2f}", offset=0.02)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(out_dir / "volume_difference.png", dpi=180)
    plt.close(fig)

    write_html_dashboard(
        out_dir / "dashboard.html",
        "STL Visual Summary",
        "Aggregated geometry overlap, layer-level change, volume difference, and alignment drift across all STL comparisons.",
        rows,
        [
            "visual_summary.png",
            "change_heatmap.png",
            "layer_change_heatmap.png",
            "volume_difference.png",
        ],
        [
            ("Case", lambda r: r["label"]),
            ("Global IoU", lambda r: pct_text(r["design_match_percent"])),
            ("Mean Layer IoU", lambda r: pct_text(r["mean_layer_iou_percent"])),
            ("Min Layer IoU", lambda r: pct_text(r["min_layer_iou_percent"])),
            ("Volume Change", lambda r: pct_text(r["volume_change_percent"])),
            ("Centroid Drift", lambda r: f"{r['centroid_distance_mm']:.2f} mm"),
            ("Needs Alignment", lambda r: "yes" if r["needs_alignment"] else "no"),
        ],
    )

    best = max(rows, key=lambda row: row["design_match_percent"])
    worst = min(rows, key=lambda row: row["design_match_percent"])
    volume = max(rows, key=lambda row: abs(row["volume_change_percent"]))
    (out_dir / "README.md").write_text(
        f"""# STL Visual Summary

Generated from `{STL_ROOT.relative_to(ROOT)}`.

## Main findings

- Best global geometry match: **{best['label']}** at {pct_text(best['design_match_percent'])} design IoU.
- Largest global geometry change: **{worst['label']}** at {pct_text(worst['design_match_percent'])} design IoU.
- Largest volume delta: **{volume['label']}** at {pct_text(volume['volume_change_percent'])} volume change.

## Files

- `dashboard.html` - visual report with all plots and a compact table.
- `visual_summary.png` - main four-panel overview.
- `change_heatmap.png` - cross-case heatmap of geometry-change metrics.
- `layer_change_heatmap.png` - normalized build-height heatmap for where layer changes happen.
- `volume_difference.png` - volume difference between original and generated STL.
- `stl_summary.csv` - source table for the plots.
""",
        encoding="utf-8",
    )


def main():
    summarize_gcode()
    summarize_stl()
    print(f"Wrote G-code summary to {GCODE_ROOT / 'summary'}")
    print(f"Wrote STL summary to {STL_ROOT / 'summary'}")


if __name__ == "__main__":
    main()
