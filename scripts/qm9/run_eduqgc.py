from typing import Dict, List, Tuple, Any
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Local imports
from scripts.node.base import DATA_ROOT
from scripts.qm9.datasets import QM9Binary
from qm9_utils import (
    set_reproducibility,
    setup_device,
    setup_directories,
    visualize_dataset_statistics,
    visualize_training_metrics,
    visualize_test_results,
    save_model_and_results,
    print_experiment_summary,
)
from scripts.qm9.model_eduqgc_og import EDU_QGC, OneRatioAggregator


class QM9EDUQGCModel(nn.Module):
    """
    Complete QM9 model combining EDU-QGC with aggregator and output layer.
    """

    def __init__(
        self,
        n_outputs: int = 2,  # Binary classification
        qb_per_node: int = 1,
        n_layers: int = 3,
        mlp_hidden: int = 15,
    ):
        """
        Initialize complete model.

        Args:
            n_outputs: Number of output targets (2 for binary classification)
            qb_per_node: Qubits per node in EDU-QGC
            n_layers: Number of quantum layers
            mlp_hidden: Hidden dimension in aggregator
        """
        super().__init__()
        self.eduqgc = EDU_QGC(qb_per_node=qb_per_node, n_layers=n_layers)
        self.aggregator = OneRatioAggregator(
            mlp_hidden_dim=mlp_hidden, mlp_n_outputs=n_outputs
        )
        # self.output = nn.Linear(1, n_outputs)

    def forward(self, data: Data) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: Graph data

        Returns:
            Model output (logits for classification)
        """
        probs = self.eduqgc(data)
        aggregated = self.aggregator(probs).unsqueeze(0)  # .unsqueeze(0)
        # Reshape to [1, 1] for linear layer to output [1, 2]
        # output = self.output(aggregated.unsqueeze(0).unsqueeze(0))

        return aggregated  # Shape: [1, 2] for CrossEntropyLoss


# TODO: Use when explanation metrics have been added
# class ModelWrapper(nn.Module):
#     """
#     Wrapper to adapt EDU-QGC model for original StGraphLIME interface.
#     StGraphLIME expects model(x, edge_index), but EDU-QGC expects model(data).
#     """

#     def __init__(self, eduqgc_model: nn.Module):
#         """
#         Initialize wrapper.

#         Args:
#             eduqgc_model: The EDU-QGC model to wrap
#         """
#         super().__init__()
#         self.eduqgc_model = eduqgc_model

#     def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
#         """
#         Forward pass compatible with StGraphLIME interface.

#         Args:
#             x: Node features [num_nodes, num_features]
#             edge_index: Edge connectivity [2, num_edges]

#         Returns:
#             Model predictions
#         """
#         # Create graph data object for EDU-QGC
#         data = Data(x=x, edge_index=edge_index)

#         # Get prediction from EDU-QGC
#         output = self.eduqgc_model(data)

#         # For regression, convert to classification-like probabilities for explanation
#         # Use sigmoid to convert to [0,1] and create binary classification format
#         prob = torch.sigmoid(output).item()
#         log_probs = torch.log(torch.tensor([1 - prob, prob]))
#         return log_probs.unsqueeze(0)  # Add batch dimension


# === Data Preparation Functions ===


def prepare_qm9binary_dataset(
    test_size: float = 0.2,
    val_size: float = 0.1,
    min_nodes: int = 3,
    max_nodes: int = 10,
    seed: int = 42,
) -> Tuple[QM9Binary, List[int], List[int], List[int], np.ndarray, Dict[str, Any]]:
    """
    Prepare QM9Binary dataset for binary classification using all available data.

    Args:
        test_size: Proportion of dataset for testing
        val_size: Proportion of dataset for validation
        min_nodes: Minimum number of nodes per graph
        max_nodes: Maximum number of nodes per graph
        seed: Random seed for reproducibility

    Returns:
        Tuple of (dataset, train_idx, val_idx, test_idx, targets, metadata)
    """
    print("Loading QM9Binary dataset...")

    # Load the QM9Binary dataset
    dataset = QM9Binary(
        root=DATA_ROOT / "QM9_qgxai",
        min_nodes=min_nodes,
        max_nodes=max_nodes,
        force_reload=False,
    )

    print(f"Loaded {len(dataset)} graphs")
    print(f"Features per node: {dataset.num_features}")
    print(f"Number of classes: {dataset.num_classes}")

    # Extract targets from all available data
    targets = np.array([data.y.item() for data in dataset])

    # Create train/val/test splits
    n_total = len(dataset)
    indices = np.arange(n_total)

    # Split indices
    train_val_idx, test_idx = train_test_split(
        indices, test_size=test_size, random_state=seed, stratify=targets
    )

    # Further split train into train and val
    train_targets = targets[train_val_idx]
    train_idx, val_idx = train_test_split(
        train_val_idx,
        test_size=val_size / (1 - test_size),
        random_state=seed,
        stratify=train_targets,
    )

    print(
        f"Dataset splits - Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}"
    )

    # Count class distribution
    train_labels = targets[train_idx]
    val_labels = targets[val_idx]
    test_labels = targets[test_idx]

    print(
        f"Train class distribution - Class 0: {np.sum(train_labels == 0)}, Class 1: {np.sum(train_labels == 1)}"
    )
    print(
        f"Val class distribution - Class 0: {np.sum(val_labels == 0)}, Class 1: {np.sum(val_labels == 1)}"
    )
    print(
        f"Test class distribution - Class 0: {np.sum(test_labels == 0)}, Class 1: {np.sum(test_labels == 1)}"
    )

    # Create metadata
    metadata = {
        "target_properties": "Binary Classification (QM9Binary)",
        "num_classes": 2,
        "n_samples": len(dataset),
        "train_size": len(train_idx),
        "val_size": len(val_idx),
        "test_size": len(test_idx),
        "min_nodes": min_nodes,
        "max_nodes": max_nodes,
    }

    return (
        dataset,
        train_idx.tolist(),
        val_idx.tolist(),
        test_idx.tolist(),
        targets,
        metadata,
    )


def create_dataloaders(
    dataset: QM9Binary,
    train_idx: List[int],
    val_idx: List[int],
    test_idx: List[int],
    targets: np.ndarray,
    metadata: Dict[str, Any],
    batch_size: int = 1,  # EDU-QGC works on single graphs
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create PyTorch Geometric DataLoaders with proper binary classification labels.

    Args:
        dataset: QM9Binary dataset
        train_idx, val_idx, test_idx: Data split indices
        targets: Target values (binary labels)
        metadata: Dataset metadata
        batch_size: Batch size (should be 1 for EDU-QGC)

    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """

    def create_split_data(indices: List[int]) -> List[Data]:
        split_data = []
        for idx in indices:
            data = dataset[idx].clone()
            # Set target for binary classification - ensure it's a 1D tensor for CrossEntropyLoss
            data.y = torch.tensor([int(targets[idx])], dtype=torch.long)
            split_data.append(data)
        return split_data

    train_data = create_split_data(train_idx)
    val_data = create_split_data(val_idx)
    test_data = create_split_data(test_idx)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


# === Training Functions ===


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 100,
    lr: float = 0.01,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, List[float]]:
    """
    Train the QM9 EDU-QGC model.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        epochs: Number of training epochs
        lr: Learning rate
        device: Training device

    Returns:
        Training history dictionary
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.99)

    # Use CrossEntropyLoss for binary classification
    criterion = nn.CrossEntropyLoss()

    train_losses = []
    train_metrics = []
    val_losses = []
    val_metrics = []

    best_val_metric = 0  # Best accuracy for classification
    best_model_state = None

    model.to(device)

    pbar = tqdm(range(epochs), desc="Training")
    for epoch in pbar:
        # Training phase
        model.train()
        epoch_train_loss = 0
        epoch_train_preds = []
        epoch_train_targets = []

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch)  # Output logits [1, 2] for binary classification
            loss = criterion(out, batch.y.long())

            pred = out.argmax(dim=-1)
            epoch_train_preds.append(pred.cpu().item())
            epoch_train_targets.append(batch.y.cpu().item())

            loss.backward()
            optimizer.step()
            epoch_train_loss += loss.item()

        # Validation phase
        model.eval()
        epoch_val_loss = 0
        epoch_val_preds = []
        epoch_val_targets = []

        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch)

                loss = criterion(out, batch.y.long())
                pred = out.argmax(dim=-1)
                epoch_val_preds.append(pred.cpu().item())
                epoch_val_targets.append(batch.y.cpu().item())

                epoch_val_loss += loss.item()

        # Calculate metrics
        train_loss = epoch_train_loss / len(train_loader)
        val_loss = epoch_val_loss / len(val_loader)

        train_metric = accuracy_score(epoch_train_targets, epoch_train_preds)
        val_metric = accuracy_score(epoch_val_targets, epoch_val_preds)

        # Save best model (highest accuracy for classification)
        if val_metric > best_val_metric:
            best_val_metric = val_metric
            best_model_state = copy.deepcopy(model.state_dict())

        train_losses.append(train_loss)
        train_metrics.append(train_metric)
        val_losses.append(val_loss)
        val_metrics.append(val_metric)

        # Update progress bar with current metrics
        pbar.set_postfix(
            {
                "TrLoss": f"{train_loss:.4f}",
                "TrAcc": f"{train_metric:.4f}",
                "VlLoss": f"{val_loss:.4f}",
                "VlAcc": f"{val_metric:.4f}",
                "Best": f"{best_val_metric:.4f}",
            }
        )

        scheduler.step()

    # Load best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    return {
        "train_losses": train_losses,
        "train_metrics": train_metrics,
        "val_losses": val_losses,
        "val_metrics": val_metrics,
        "best_val_metric": best_val_metric,
    }


def evaluate_model(
    model: nn.Module, test_loader: DataLoader, device: torch.device
) -> Dict[str, Any]:
    """
    Evaluate model on test set for binary classification.

    Args:
        model: Trained model
        test_loader: Test data loader
        device: Evaluation device

    Returns:
        Evaluation results dictionary with accuracy, roc_auc_score, and margin
    """
    model.eval()
    model.to(device)

    test_loss = 0
    predictions = []
    prediction_probs = []
    true_labels = []

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch)  # Logits [1, 2]

            loss = criterion(out, batch.y.long())

            # Get probabilities for ROC AUC calculation
            probs = F.softmax(out, dim=-1)
            pred = out.argmax(dim=-1)

            predictions.append(pred.cpu().item())
            prediction_probs.append(probs.cpu().numpy().squeeze())  # Remove batch dim
            true_labels.append(batch.y.cpu().item())

            test_loss += loss.item()

    test_loss /= len(test_loader)

    # Convert to numpy arrays
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    prediction_probs = np.array(prediction_probs)

    # Calculate margin (confidence difference between top two classes)
    margins = []
    rso50_count = 0

    for i, prob in enumerate(prediction_probs):
        sorted_probs = np.sort(prob)[::-1]  # Sort in descending order
        margin = sorted_probs[0] - sorted_probs[1]  # Difference between top 2
        margins.append(margin)

        # Calculate RSo50: Right Side of 50% - correct predictions with confidence > 0.5
        p_class_1 = prob[1]  # Probability of class 1
        true_label = true_labels[i]

        if true_label == 1:  # Positive class
            if (
                p_class_1 >= 0.5
            ):  # Correctly predicted as positive with confidence >= 0.5
                rso50_count += 1
        else:  # Negative class (true_label == 0)
            if (
                p_class_1 < 0.5
            ):  # Correctly predicted as negative with confidence >= 0.5
                rso50_count += 1

    avg_margin = np.mean(margins)
    rso50 = rso50_count / len(prediction_probs)

    # Calculate comprehensive metrics
    results = {
        "test_loss": test_loss,
        "predictions": predictions.tolist(),
        "true_labels": true_labels.tolist(),
        "accuracy": accuracy_score(true_labels, predictions),
        "roc_auc_score": roc_auc_score(
            true_labels, prediction_probs[:, 1]
        ),  # Use prob of class 1
        "rso50": rso50,
        "margin": avg_margin,
        "classification_report": classification_report(
            true_labels, predictions, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(true_labels, predictions).tolist(),
    }

    return results


# === Explanation Functions ===

# TODO: Use when explanation metrics have been added
# def generate_explanations(
#     model: nn.Module,
#     test_loader: DataLoader,
#     device: torch.device,
#     n_samples: int = 10,
#     save_dir: Path = Path("./results"),
# ) -> List[Dict[str, Any]]:
#     """
#     Generate explanations using original StGraphLIME.

#     Args:
#         model: Trained model
#         test_loader: Test data loader
#         device: Device for computations
#         n_samples: Number of samples to explain
#         save_dir: Directory to save results

#     Returns:
#         List of explanation dictionaries
#     """
#     if n_samples <= 0:
#         print(" Explanations disabled (n_samples = 0)")
#         return []

#     save_dir.mkdir(parents=True, exist_ok=True)

#     # Create model wrapper for StGraphLIME compatibility
#     wrapped_model = ModelWrapper(model)
#     wrapped_model.to(device)

#     # Initialize original StGraphLIME explainer
#     explainer = StGraphLIME(wrapped_model, regularization="l1", lam=1e-3)

#     wrapped_model.eval()
#     explanations = []

#     # Get sample graphs for explanation
#     sample_graphs = []
#     for i, batch in enumerate(test_loader):
#         if i >= n_samples:
#             break
#         sample_graphs.append(batch)

#     print(
#         f"Generating explanations for {len(sample_graphs)} graphs using original StGraphLIME..."
#     )

#     for i, graph in enumerate(tqdm(sample_graphs, desc="Explaining")):
#         try:
#             # Get model prediction
#             graph = graph.to(device)
#             with torch.no_grad():
#                 pred = model(graph)
#                 predicted_class = pred.argmax(dim=1).item()
#                 confidence = torch.softmax(pred, dim=1).max().item()
#                 predicted_value = predicted_class

#             # Generate explanation using original StGraphLIME
#             importance_scores = explainer.explain_nodes(
#                 graph, device, num_samples=100, num_remove=2
#             )

#             explanations.append(
#                 {
#                     "graph_idx": i,
#                     "predicted_value": predicted_value,
#                     "true_value": graph.y.cpu().numpy(),
#                     "confidence": confidence,
#                     "importance_scores": importance_scores,
#                     "num_nodes": graph.x.size(0),
#                     "num_edges": graph.edge_index.size(1),
#                 }
#             )

#         except Exception as e:
#             print(f"Error explaining graph {i}: {e}")
#             continue

#     return explanations


# === Main Experiment Function ===


def run_qm9_eduqgc_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Run complete QM9 EDU-QGC experiment for binary classification.

    Args:
        config: Experiment configuration dictionary

    Returns:
        Complete results dictionary
    """
    print("Starting QM9 EDU-QGC Binary Classification Experiment")
    print("=" * 60)

    # Set reproducibility
    set_reproducibility(config["seed"])
    device = setup_device()

    # Setup directories
    results_dir, graphs_dir, metrics_dir, timestamp = setup_directories(
        config["exp_name"]
    )

    # Prepare dataset
    print("Preparing QM9Binary dataset...")
    dataset, train_idx, val_idx, test_idx, targets, metadata = (
        prepare_qm9binary_dataset(
            test_size=config["test_size"],
            val_size=config["val_size"],
            seed=config["seed"],
        )
    )

    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(
        dataset,
        train_idx,
        val_idx,
        test_idx,
        targets,
        metadata,
        batch_size=config["batch_size"],
    )

    # Visualize dataset statistics
    visualize_dataset_statistics(
        dataset, train_idx, val_idx, test_idx, targets, metadata, graphs_dir
    )

    # Initialize model for binary classification
    model = QM9EDUQGCModel(
        n_outputs=2,  # Binary classification
        qb_per_node=config["qb_per_node"],
        n_layers=config["n_layers"],
        mlp_hidden=config["mlp_hidden"],
    )

    print(f"Model parameters: {sum(p.numel() for p in model.parameters())}")

    # Train model
    print("Training model...")
    history = train_model(
        model,
        train_loader,
        val_loader,
        epochs=config["epochs"],
        lr=config["learning_rate"],
        device=device,
    )

    # Visualize training metrics
    visualize_training_metrics(history, graphs_dir)

    # Evaluate model
    print("Evaluating model...")
    test_results = evaluate_model(model, test_loader, device)

    # Visualize test results
    visualize_test_results(test_results, graphs_dir)

    # Save everything
    complete_results = {
        "config": config,
        "metadata": metadata,
        "history": history,
        "test_results": test_results,
    }

    save_model_and_results(model, complete_results, results_dir, timestamp)

    # Print summary
    print_experiment_summary(
        results_dir,
        config["exp_name"],
        timestamp,
        device,
        config["epochs"],
        test_results,
    )

    return complete_results


if __name__ == "__main__":
    # Example experiment configuration for binary classification
    MODEL_NAME = "eduqgc"  # NOTE: eduqgc is eqgc for us # CHANGEME:
    DATASET_NAME = "qm9binary"

    config = {
        "exp_name": f"{DATASET_NAME}_{MODEL_NAME}",
        "seed": 42,
        # Dataset config
        "test_size": 0.2,
        "val_size": 0.1,
        # Model config
        "qb_per_node": 1,
        "n_layers": 4,
        "mlp_hidden": 8,
        "batch_size": 1,  # NOTE: EDU-QGC processes single graphs
        # Training config
        "epochs": 10,
        "learning_rate": 0.01,
    }

    # Run experiment
    results = run_qm9_eduqgc_experiment(config)
    print("Experiment completed successfully!")
