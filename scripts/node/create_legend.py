import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Apply Nature style
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['font.size'] = 48
plt.rcParams['axes.linewidth'] = 12
plt.rcParams['xtick.major.width'] = 12
plt.rcParams['ytick.major.width'] = 12
plt.rcParams['xtick.major.size'] = 24
plt.rcParams['ytick.major.size'] = 24

# Create legend information figure
fig, ax = plt.subplots(figsize=(16, 10))
ax.axis('off')

# Title
ax.text(0.5, 0.85, 'Plot Legend', 
        ha='center', va='top', fontsize=72, fontweight='bold',
        transform=ax.transAxes)

# Legend items with large fonts
legend_items = [
    ('Shaded Region', '90% Confidence Interval'),
    ('Blue Line', 'Mean Score'),
    ('○ (Circle)', 'Target Node')
]

y_start = 0.65
y_spacing = 0.2

for i, (symbol, description) in enumerate(legend_items):
    y_pos = y_start - i * y_spacing
    
    # Symbol
    ax.text(0.15, y_pos, symbol, 
            ha='left', va='center', fontsize=56, fontweight='bold',
            transform=ax.transAxes, color='#1f77b4')
    
    # Description
    ax.text(0.55, y_pos, description, 
            ha='left', va='center', fontsize=56,
            transform=ax.transAxes)

# Add rectangle border
rect = plt.Rectangle((0.05, 0.05), 0.9, 0.9, 
                      fill=False, edgecolor='black', linewidth=4,
                      transform=ax.transAxes)
ax.add_patch(rect)

plt.tight_layout()

# Save the legend
save_dir = Path('saved_graphs_all')
save_dir.mkdir(exist_ok=True)
save_path = save_dir / 'legend_information.png'
fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')

print(f"Legend saved to {save_path}")
