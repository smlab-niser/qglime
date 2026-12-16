import random
from typing import List, Tuple, Optional
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx, to_networkx

# Training: 3x3 grids (9 nodes), Test: 4x4 grids (16 nodes)
SIZE_GRID_TRAIN = 3
SIZE_GRID_TEST = 4
NUM_FEATURES = 1
NUM_CLASSES = 4  # Rectangle, Line, Empty, Line+Rectangle




def gen_data(size_grid: int = SIZE_GRID_TRAIN) -> List[Data]:
    """
    Generate grid graph dataset with patterns (similar to StGraphLIME reference).
    
    This function generates graphs with different patterns:
    - Class 1: Rectangle patterns (2x2 activated nodes forming rectangles)
    - Class 0: Line patterns (horizontal/vertical lines of activated nodes)
    - Class 2: Empty grids (no activated nodes)
    - Class 3: Mixed patterns (line + rectangle)
    
    Args:
        size_grid: Size of the grid (size_grid x size_grid)
        
    Returns:
        List of Data objects representing grid graphs
    """
    data = []
    
    # Generate Rectangle patterns (Class 1)
    for nc in range(0, size_grid * size_grid):
        # Skip if rectangle would go out of bounds
        if nc % size_grid == size_grid - 1:
            continue
        if nc // size_grid == size_grid - 1:
            continue
        
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([1])  # Rectangle class
        # Activate 2x2 rectangle starting at position nc
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    # Generate Line patterns (Class 0)
    # Vertical lines
    for loc in range(size_grid):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])  # Line class
        # Activate vertical line
        g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        data.append(g)
    
    # Horizontal lines
    for loc in range(size_grid):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])  # Line class
        loc_offset = loc * size_grid
        # Activate horizontal line
        g.x[[loc_offset + i for i in range(size_grid)]] = 1.0
        data.append(g)
    
    # Generate Empty grids (Class 2)
    for _ in range(50):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([2])  # Empty class
        data.append(g)
    
    # Generate Mixed patterns (Class 3) - Line + Rectangle
    for _ in range(50):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([3])  # Mixed class
        
        # Add random line (vertical or horizontal)
        is_vertical = random.choice([True, False])
        if is_vertical:
            loc = random.randint(0, size_grid - 1)
            g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        else:
            loc = random.randint(0, size_grid - 1)
            loc_offset = loc * size_grid
            g.x[[loc_offset + i for i in range(size_grid)]] = 1.0
        
        # Add random rectangle
        nc = random.randint(0, g.num_nodes - 1)
        while nc % size_grid >= size_grid - 1 or nc // size_grid >= size_grid - 1:
            nc = random.randint(0, g.num_nodes - 1)
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    # Add more augmented samples for each class
    # More random rectangles (Class 1)
    for _ in range(30):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([1])
        # Random rectangle position
        nc = random.randint(0, g.num_nodes - 1)
        while nc % size_grid >= size_grid - 1 or nc // size_grid >= size_grid - 1:
            nc = random.randint(0, g.num_nodes - 1)
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    # More random lines (Class 0)
    for _ in range(30):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])
        is_vertical = random.choice([True, False])
        loc = random.randint(0, size_grid - 1)
        if is_vertical:
            g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        else:
            g.x[[loc * size_grid + i for i in range(size_grid)]] = 1.0
        data.append(g)
    
    return data


def gen_val_data(size_grid: int = SIZE_GRID_TRAIN) -> List[Data]:
    """
    Generate validation dataset (smaller subset for validation during training).
    
    Args:
        size_grid: Size of the grid (size_grid x size_grid)
        
    Returns:
        List of Data objects for validation
    """
    data = []
    
    # Generate a few Rectangle patterns
    for nc in range(0, 2):
        if nc % size_grid == size_grid - 1:
            continue
        if nc // size_grid == size_grid - 1:
            continue
        
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([1])
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    # Generate a few Line patterns
    for loc in range(0, 1):
        # Vertical line
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])
        g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        data.append(g)
        
        # Horizontal line
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])
        loc_offset = loc * size_grid
        g.x[[loc_offset + i for i in range(size_grid)]] = 1.0
        data.append(g)
    
    return data


def gen_exp_data(size_grid: int = SIZE_GRID_TEST) -> List[Data]:
    """
    Generate test/explanation dataset (for model evaluation and explainability).
    
    This generates a test set with different patterns, excluding some training samples
    to ensure test samples are different from early training samples.
    
    Args:
        size_grid: Size of the grid (size_grid x size_grid) - typically larger than training
        
    Returns:
        List of Data objects for testing/explanation
    """
    data = []
    
    # Generate ALL Rectangle patterns for test (comprehensive coverage)
    for nc in range(0, size_grid * size_grid):
        if nc % size_grid == size_grid - 1:
            continue
        if nc // size_grid == size_grid - 1:
            continue
        
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([1])
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    # Generate ALL Line patterns
    for loc in range(0, size_grid):
        # Vertical line
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])
        g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        data.append(g)
        
        # Horizontal line
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        # edge_index already sorted from from_networkx
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([0])
        loc_offset = loc * size_grid
        g.x[[loc_offset + i for i in range(size_grid)]] = 1.0
        data.append(g)
    
    return data

# Monkey patch gen_exp_data to add more test samples
_original_gen_exp_data = gen_exp_data

def gen_exp_data_enhanced(size_grid: int = SIZE_GRID_TEST) -> List[Data]:
    data = _original_gen_exp_data(size_grid)
    
    # Add Empty grids (Class 2)
    for _ in range(20):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([2])
        data.append(g)
    
    # Add Mixed patterns (Class 3)
    for _ in range(20):
        grid = nx.grid_graph((size_grid, size_grid))
        grid = nx.convert_node_labels_to_integers(grid)
        g = from_networkx(grid)
        g.x = torch.zeros((g.num_nodes, 1), dtype=torch.float)
        g.y = torch.LongTensor([3])
        is_vertical = random.choice([True, False])
        loc = random.randint(0, size_grid - 1)
        if is_vertical:
            g.x[[loc + size_grid * i for i in range(size_grid)]] = 1.0
        else:
            g.x[[loc * size_grid + i for i in range(size_grid)]] = 1.0
        nc = random.randint(0, g.num_nodes - 1)
        while nc % size_grid >= size_grid - 1 or nc // size_grid >= size_grid - 1:
            nc = random.randint(0, g.num_nodes - 1)
        g.x[[nc, nc + 1, nc + size_grid, nc + size_grid + 1]] = 1.0
        data.append(g)
    
    return data

gen_exp_data = gen_exp_data_enhanced


def visualize_grid_samples(
    data_list: List[Data],
    save_path: Path,
    num_samples: int = 12,
    title: str = "Grid Dataset Samples",
    class_names: List[str] = None,
) -> None:
    """
    Visualize grid graph samples and save to file.
    
    Args:
        data_list: List of Data objects to visualize
        save_path: Path to save the visualization
        num_samples: Number of samples to visualize
        title: Title for the plot
        class_names: Names for each class (default: ["Line", "Rectangle", "Empty", "Mixed"])
    """
    if class_names is None:
        class_names = ["Line", "Rectangle", "Empty", "Mixed"]
    
    # Sample graphs to visualize
    num_samples = min(num_samples, len(data_list))
    indices = torch.randperm(len(data_list))[:num_samples].tolist()
    
    # Create subplots
    cols = 4
    rows = (num_samples + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 3 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, data_idx in enumerate(indices):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        data = data_list[data_idx]
        
        # Convert to networkx for visualization
        G = to_networkx(data, to_undirected=True)
        
        # Get grid size
        num_nodes = data.x.size(0)
        grid_size = int(num_nodes ** 0.5)
        
        # Create grid layout
        pos = {i: (i % grid_size, grid_size - 1 - i // grid_size) for i in range(num_nodes)}
        
        # Get node colors based on features
        node_colors = ['#ff6b6b' if data.x[i].item() > 0.5 else '#4ecdc4' for i in range(num_nodes)]
        
        # Draw graph
        nx.draw(
            G, pos, 
            node_color=node_colors,
            node_size=500,
            with_labels=True,
            font_size=8,
            font_color='white',
            edge_color='#95a5a6',
            linewidths=2,
            ax=ax
        )
        
        # Add title with class
        class_label = int(data.y.item())
        ax.set_title(f'{class_names[class_label]} (Class {class_label})', fontsize=10, fontweight='bold')
        ax.axis('off')
    
    # Hide unused subplots
    for idx in range(num_samples, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    # Save figure
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved visualization to {save_path}")


def visualize_class_distribution(
    data_list: List[Data],
    save_path: Path,
    title: str = "Class Distribution",
    class_names: List[str] = None,
) -> None:
    """
    Visualize class distribution in the dataset.
    
    Args:
        data_list: List of Data objects
        save_path: Path to save the visualization
        title: Title for the plot
        class_names: Names for each class
    """
    if class_names is None:
        class_names = ["Line", "Rectangle", "Empty", "Mixed"]
    
    # Count classes
    class_counts = torch.zeros(NUM_CLASSES, dtype=torch.long)
    for data in data_list:
        class_counts[data.y.item()] += 1
    
    # Create bar plot
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    bars = ax.bar(range(NUM_CLASSES), class_counts.numpy(), color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    # Add value labels on bars
    for i, (bar, count) in enumerate(zip(bars, class_counts)):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(count)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    ax.set_xlabel('Class', fontsize=12, fontweight='bold')
    ax.set_ylabel('Count', fontsize=12, fontweight='bold')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_xticklabels([f'{name}\n(Class {i})' for i, name in enumerate(class_names)])
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved class distribution to {save_path}")

