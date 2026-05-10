# Stanford Colors Template Guide

## Overview
All figures in this project now use a consistent Stanford color palette for professional, cohesive visualizations. This ensures brand consistency and improves readability.

---

## Color Palette Definition

### Primary Colors
| Color | Hex | Use Case |
|-------|-----|----------|
| **Cardinal Red** | `#8C1515` | Main predictions, primary dataset |
| **Cardinal Red Light** | `#B83A4B` | Secondary elements, lighter emphasis |
| **Cardinal Red Dark** | `#820000` | Darkest accents, strong emphasis |
| **Black** | `#2E2D29` | Text, labels, axes |
| **Cool Grey** | `#53565A` | Grid lines, borders, secondary elements |

### Secondary Colors (for variety)
| Color | Hex | Use Case |
|-------|-----|----------|
| **Palo Alto** | `#175E54` | Ground Truth / Reference data |
| **Palo Verde** | `#279989` | Baseline / Alternative comparison |
| **Sky** | `#4298B5` | Secondary scatter plots, gradients |
| **Lagunita** | `#007C92` | Tertiary emphasis |
| **Poppy** | `#E98300` | Accent, highlights |
| **Spirited** | `#E04F39` | Important data points, emphasis |
| **Illuminating** | `#FEDD5C` | Information boxes, callouts |

---

## Implementation

### Step 1: Add Color Dictionary
Add to the top of your script (already done in `reconstruct_capv_curves.py`):

```python
STANFORD_COLORS = {
    "cardinal_red": "#8C1515",
    "cardinal_red_light": "#B83A4B",
    "cardinal_red_dark": "#820000",
    "black": "#2E2D29",
    "cool_grey": "#53565A",
    "palo_alto": "#175E54",
    "palo_verde": "#279989",
    "sky": "#4298B5",
    # ... (complete definition in reconstruct_capv_curves.py)
}
```

### Step 2: Configure Matplotlib Defaults
```python
plt.rcParams['axes.edgecolor'] = STANFORD_COLORS['cool_grey']
plt.rcParams['axes.labelcolor'] = STANFORD_COLORS['black']
plt.rcParams['text.color'] = STANFORD_COLORS['black']
```

### Step 3: Apply in Visualizations
Use colors consistently across all plots:

```python
# Lines: use cardinal_red for predictions, palo_alto for reference
ax.plot(x, y, color=STANFORD_COLORS['cardinal_red'], linewidth=2.5)

# Histograms: use cardinal_red for main, palo_verde for baseline
ax.hist(data, color=STANFORD_COLORS['cardinal_red'], edgecolor=STANFORD_COLORS['black'])

# Scatter: use spirited for emphasis
ax.scatter(x, y, color=STANFORD_COLORS['spirited'], edgecolors=STANFORD_COLORS['black'])

# Grid: always cool_grey
ax.grid(True, alpha=0.25, color=STANFORD_COLORS['cool_grey'], linestyle='--')

# Legend: use cool_grey border
ax.legend(framealpha=0.95, edgecolor=STANFORD_COLORS['cool_grey'])
```

---

## Applied Changes to `reconstruct_capv_curves.py`

### ✅ Visualization 1: Sample Reconstructed Curves
- **Ground Truth**: Palo Alto (teal)
- **Predicted (3 PCs)**: Cardinal Red
- **Grid**: Cool Grey with dashed lines
- **Background**: Light grey (#FAFAFA)

### ✅ Visualization 2: Error Distribution (2x2 grid)
- **3 PCs RMSE**: Cardinal Red histogram
- **3 PCs MAE**: Cardinal Red Light histogram
- **Baseline RMSE**: Palo Verde histogram
- **Baseline MAE**: Palo Verde Light histogram
- **All borders**: Black edges, cool grey grid

### ✅ Visualization 2b: End-of-Curve Analysis (2x2 grid)
- **Parity Plot**: Spirited scatter points, Cardinal Red Dark diagonal
- **Absolute Error**: Poppy histogram
- **Percentage Error**: Lagunita histogram
- **Error vs True**: Sky scatter points
- **All**: Illuminating info boxes for callouts

### ✅ Visualization 3: Variance Explained
- **PCA Line**: Palo Verde with light markers
- **3 PC Highlight**: Cardinal Red zone fill
- **3 PC Point**: Cardinal Red with light fill and dark edge
- **Info Box**: Illuminating background

### ✅ Visualizations 4-6: Superposed Curves
- **Custom Colormap**: Sky → Palo Verde → Poppy (cycle progression)
- **Ground Truth (V4)**: Uses Stanford colormap by cycle
- **Predicted (V5)**: Uses Stanford colormap by cycle
- **Side-by-side (V6)**: Dual Stanford colormaps

---

## Styling Consistency Checklist

- [x] Figure background: White
- [x] Axis background: Light grey (#FAFAFA)
- [x] Grid lines: Cool grey, dashed, alpha=0.25
- [x] Axis labels: Bold, larger font (12-13pt)
- [x] Titles: Bold, largest font (13-14pt)
- [x] Legend: Framealpha=0.95, cool grey edge
- [x] All text: Black color
- [x] Scatter marker edges: Black, 1.5pt width
- [x] Histogram edges: Black, 1.5pt width
- [x] Line widths: 2.5pt (consistent)

---

## Applying to Other Scripts

To use this template in other visualization scripts:

1. Copy the `STANFORD_COLORS` dictionary definition
2. Configure matplotlib rcParams as shown
3. Use the `LinearSegmentedColormap` for gradient colormaps:
   ```python
   from matplotlib.colors import LinearSegmentedColormap
   stanford_cmap = LinearSegmentedColormap.from_list(
       "stanford", 
       [STANFORD_COLORS['sky'], STANFORD_COLORS['palo_verde'], STANFORD_COLORS['poppy']]
   )
   ```

---

## Reference Files
- **Script Updated**: `battery_eis_transfer/scripts/reconstruct_capv_curves.py`
- **Memory Guide**: `/memories/repo/stanford_colors_palette.md`

---

**Created**: March 2026  
**Status**: Template complete and applied to all 6 visualizations
