import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from pathlib import Path

# Don't use SciencePlots - just set params directly

# VERY VERY VERY LARGE FONTS
plt.rcParams['font.size'] = 4000
plt.rcParams['legend.fontsize'] = 4800
plt.rcParams['font.weight'] = 'normal'

# Create a standalone legend image (much larger figure to accommodate huge fonts)
# Wide and short for horizontal legend
fig_legend = plt.figure(figsize=(180, 40))
ax_legend = fig_legend.add_subplot(111)

# Create custom legend elements matching the plot (scaled up)
legend_elements = [
        Line2D([0], [0], color='blue', linewidth=300, label='Mean Score'),
        Patch(facecolor='blue', alpha=0.3, edgecolor='blue', linewidth=200, label='90% Confidence'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='darkgreen',
            markersize=4000, markeredgecolor='white', markeredgewidth=256,
            linestyle='', label='Target')
]

# Create legend only (no plot)
legend = ax_legend.legend(handles=legend_elements, loc='center',
                         fontsize=4800, frameon=True,
                         edgecolor='black', fancybox=False,
                         framealpha=1.0, borderpad=6.0,
                         handlelength=6, handleheight=6,
                         ncol=len(legend_elements))
legend.get_frame().set_linewidth(48)

# Hide axes
ax_legend.axis('off')

# Save the legend
output_dir = Path('saved_graphs_all')
output_dir.mkdir(exist_ok=True)
save_path = output_dir / "legend_only.png"
fig_legend.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
print(f"Saved: {save_path}")

plt.close()
