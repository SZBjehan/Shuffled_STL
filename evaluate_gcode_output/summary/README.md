# G-code Visual Summary

Generated from `evaluate_gcode_output`.

## Main findings

- Best average toolpath match: **nut 6x9** at 99.95% mean IoU.
- Largest average toolpath change: **Cube 30 30 6** at 93.09% mean IoU.
- Largest material usage delta: **bolt 25x8** at 5.45% total extrusion change.

## Files

- `dashboard.html` - visual report with all plots and a compact table.
- `visual_summary.png` - main four-panel overview.
- `change_heatmap.png` - cross-case heatmap of change metrics.
- `layer_change_heatmap.png` - normalized build-height heatmap for where layer changes happen.
- `material_usage_difference.png` - ground-truth vs generated total extrusion.
- `gcode_summary.csv` and `material_usage_summary.csv` - source tables for the plots.
