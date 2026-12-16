import numpy as np
from enum import Enum
from typing import Dict, List, Tuple, Optional

import torch
from torch_geometric.data import Data
from sklearn.linear_model import LogisticRegression

# Local imports
from hsic import HSICLasso, HSICGroupLasso, HSICFusedLasso
from expl_node import (
    random_node_perturbation as _node_random_perturb,
    rw_node_perturbation as _node_rw_perturb,
)

# CHECK: Decouple into separate edge experiment folder - data, explainers, etc.
try:
    from expl_edge import (
        create_edge_perturbations as _edge_perturb,
        undirected_edge_pairs,
        edge_groups_from_pairs,
        edge_fused_pairs_from_pairs,
    )
except Exception:
    # expl_edge is optional for node explanations; provide placeholders that raise if used
    def _edge_perturb(*args, **kwargs):
        raise RuntimeError("expl_edge not available in this environment")

    def undirected_edge_pairs(*args, **kwargs):
        raise RuntimeError("expl_edge not available in this environment")

    def edge_groups_from_pairs(*args, **kwargs):
        raise RuntimeError("expl_edge not available in this environment")

    def edge_fused_pairs_from_pairs(*args, **kwargs):
        raise RuntimeError("expl_edge not available in this environment")


# ------------------
# Utility functions
# ------------------
def _edges_list(edge_index: torch.Tensor) -> List[Tuple[int, int]]:
    """
    Convert edge_index (2, E) into list of (u, v) tuples.

    """
    if edge_index.numel() == 0:
        return []
    return list(zip(edge_index[0].tolist(), edge_index[1].tolist()))


def _connected_component_groups(
    num_nodes: int, edge_index: torch.Tensor
) -> List[List[int]]:
    """
    Return connected components as groups of node indices.

    Uses BFS on an undirected graph defined by edge_index.

    """
    # Build adjacency list
    adj_list: List[List[int]] = [[] for _ in range(num_nodes)]
    for i in range(edge_index.size(1)):
        u = int(edge_index[0, i].item())
        v = int(edge_index[1, i].item())
        # Undirected
        adj_list[u].append(v)
        adj_list[v].append(u)

    groups: List[List[int]] = []
    visited = [False] * num_nodes

    from collections import deque

    for start in range(num_nodes):
        if visited[start]:
            continue
        # BFS
        visited[start] = True
        q = deque([start])
        group = [start]
        while q:
            u = q.popleft()
            for w in adj_list[u]:
                if not visited[w]:
                    visited[w] = True
                    q.append(w)
                    group.append(w)
        groups.append(group)

    return groups


def _create_node_groups(num_nodes: int, edge_index: torch.Tensor) -> List[List[int]]:
    """
    Return groups as (node i plus its immediate neighbors), non-overlapping.

    Matches the original grouping behavior used in both explainers.

    """
    # Build adjacency list
    adj_list: List[List[int]] = [[] for _ in range(num_nodes)]
    for i in range(edge_index.size(1)):
        u = int(edge_index[0, i].item())
        v = int(edge_index[1, i].item())
        adj_list[u].append(v)
        adj_list[v].append(u)

    groups: List[List[int]] = []
    visited = [False] * num_nodes

    for i in range(num_nodes):
        if visited[i]:
            continue
        group = [i]
        visited[i] = True
        for nb in adj_list[i]:
            if not visited[nb]:
                visited[nb] = True
                group.append(nb)
        groups.append(group)

    return groups


def _predict_graphs(
    model: torch.nn.Module, graphs: List[Data], device: torch.device
) -> np.ndarray:
    """
    Run model predictions on a list of graphs and return probabilities.

    Handles graphs with no edges by providing default neutral predictions.
    Assumes model returns logits, hence applies sigmoid().

    """
    preds: List[np.ndarray] = []
    model.eval()

    with torch.no_grad():
        for g in graphs:
            if g.edge_index.size(1) > 0:
                # Ensure graph tensors are torch tensors on `device` and correct dtype
                try:
                    if hasattr(g, "x"):
                        if isinstance(g.x, np.ndarray):
                            g.x = torch.tensor(g.x, dtype=torch.float)
                        g.x = g.x.to(device=device, dtype=torch.float)
                    if hasattr(g, "edge_index"):
                        if isinstance(g.edge_index, np.ndarray):
                            g.edge_index = torch.tensor(g.edge_index, dtype=torch.long)
                        else:
                            g.edge_index = g.edge_index.long()
                        g.edge_index = g.edge_index.to(device=device)
                except Exception:
                    # best-effort conversion; leave as-is if conversion fails
                    try:
                        g.x = g.x.to(device)
                        g.edge_index = g.edge_index.to(device)
                    except Exception:
                        pass

                try:
                    if model.__class__.__name__ == "EQGCModel":
                        out = model(g, sample_in_eval=True).unsqueeze(0)
                    else:
                        out = model(g).unsqueeze(0)
                except Exception as e:
                    # Likely CUDA kernel error for this particular perturbed graph.
                    # Print diagnostics and attempt CPU fallback for this graph.
                    try:
                        fr = g.edge_index[0].min().item(), g.edge_index[0].max().item()
                        to = g.edge_index[1].min().item(), g.edge_index[1].max().item()
                    except Exception:
                        fr = to = (None, None)
                    # Attempt CPU fallback
                    try:
                        # Move graph to CPU
                        g_cpu = g.clone() if hasattr(g, 'clone') else g
                        try:
                            g_cpu.x = g_cpu.x.cpu()
                            g_cpu.edge_index = g_cpu.edge_index.cpu()
                        except Exception:
                            pass
                        # Move model to CPU temporarily
                        model_dev_before = None
                        try:
                            model_dev_before = next(model.parameters()).device
                        except Exception:
                            model_dev_before = None
                        model_cpu = model.cpu()
                        if model_cpu.__class__.__name__ == "EQGCModel":
                            out = model_cpu(g_cpu, sample_in_eval=True).unsqueeze(0)
                        else:
                            out = model_cpu(g_cpu).unsqueeze(0)
                        # Move model back to original device
                        try:
                            if model_dev_before is not None:
                                model.to(model_dev_before)
                        except Exception:
                            pass
                    except Exception as e2:
                        print(f"CPU fallback also failed: {e2}")
                        # Fallback neutral prediction
                        prob = np.array([0.5])
                        preds.append(prob)
                        continue

                # If model outputs a single logit -> binary with sigmoid
                if out.dim() == 2 and out.size(1) == 1:
                    prob = torch.sigmoid(out).cpu().numpy().flatten()
                    preds.append(prob)
                else:
                    # Multi-output (e.g., CrossEntropy logits) -> softmax and take positive class prob
                    probs = torch.nn.functional.softmax(out, dim=-1).cpu().numpy()
                    # if binary (2 classes), take class 1 probability
                    if probs.shape[1] >= 2:
                        preds.append(probs[:, 1].flatten())
                    else:
                        # fallback: take argmax-based probability
                        preds.append(probs.max(axis=1).flatten())
            else:
                # Handle graphs with no edges - provide neutral prediction
                # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
                # For binary classification with single output, neutral is 0.5
                neutral_pred = np.array([0.5])
                preds.append(neutral_pred)

    # Convert to 1D array of probabilities
    preds_arr = np.array([p.flatten()[0] for p in preds])
    return preds_arr


class PerturbationType(Enum):
    """
    Enumeration of available perturbation types for node explanation.

    - RANDOM: Randomly remove nodes without considering graph structure.
    - RANDOM_WALK: Remove nodes selected via random walk to respect connectivity.

    """

    RANDOM = "random"
    RANDOM_WALK = "random_walk"
    # Independent per-element removal with the same expected count
    # (expl_edge.create_edge_perturbations(independent=True); edge experiments only --
    # the edge drivers import THIS file, see the experimental protocol).
    INDEPENDENT = "independent"


def create_node_perturbations(
    data: Data,
    perturbation_type: PerturbationType = PerturbationType.RANDOM,
    num_remove: int = 2,
    num_samples: int = 200,
    start_node: Optional[int] = None,
) -> Tuple[list[Data], np.ndarray]:
    """
    Create perturbed graphs using the specified perturbation strategy.

    This is a unified interface for different perturbation methods, allowing
    easy switching between random and random walk-based node removal strategies.

    Args:
        data: Original graph data
        perturbation_type: Type of perturbation to use (RANDOM or RANDOM_WALK)
        num_remove: Number of nodes to remove in each perturbation
        num_samples: Number of perturbed samples to generate
        start_node: Starting node for random walk (only used for RANDOM_WALK type)

    Returns:
        Tuple containing:
        - List of perturbed graph data objects (including original as first element)
        - Binary node presence features matrix of shape (num_samples+1, num_nodes)

    Raises:
        ValueError: If an unsupported perturbation type is specified

    """
    if perturbation_type == PerturbationType.RANDOM:
        return _node_random_perturb(data, num_remove, num_samples)
    elif perturbation_type == PerturbationType.RANDOM_WALK:
        return _node_rw_perturb(data, num_remove, num_samples, start_node)
    else:
        raise ValueError(f"Unsupported perturbation type: {perturbation_type}")


class StGraphLIME:
    def __init__(
        self,
        model: torch.nn.Module,
        regularization: str = "l1",  # "l1", "group", or "fused"
        lam: float = 1e-3,
        mu: float = 1e-3,
        perturbation_type: PerturbationType = PerturbationType.RANDOM,
    ):
        """
        Initialize StGraphLIME explainer.

        Args:
            model: Trained GNN model to explain
            regularization: Type of regularization ("l1", "group", or "fused")
            lam: L1 regularization parameter
            mu: Fused regularization parameter (only used for "fused" regularization)
            perturbation_type: Strategy for generating graph perturbations

        """
        self.model = model
        self.regularization = regularization
        self.lam = lam
        self.mu = mu
        self.perturbation_type = perturbation_type

    def explain_nodes(
        self,
        data: Data,
        device: torch.device,
        num_samples: int = 200,
        num_remove: int = 2,
    ) -> np.ndarray:
        """
        Explain node importance using the configured perturbation strategy.

        Args:
            data: Graph data to explain
            device: Device to run computations on
            num_samples: Number of perturbed samples to generate
            num_remove: Number of nodes to remove in each perturbation

        Returns:
            Importance scores for each node as numpy array of shape (num_nodes,)

        Note:
            The perturbation method used depends on the perturbation_type specified
            during initialization. RANDOM uses uniform random selection while
            RANDOM_WALK uses random walk-based selection for more structured perturbations.

        """
        # Generate perturbations using the configured strategy
        perturbed_graphs, node_features = create_node_perturbations(
            data,
            perturbation_type=self.perturbation_type,
            num_remove=num_remove,
            num_samples=num_samples,
        )

        # Get model predictions (shared helper ensures identical behavior)
        predictions = _predict_graphs(self.model, perturbed_graphs, device)

        # Prepare feature matrices for each node (vectorized)
        num_nodes = data.x.size(0)
        node_features_array = np.array(
            node_features
        )  # Shape: (num_samples+1, num_nodes)

        # Create list of feature matrices, one per node (more efficient)
        X_list = [node_features_array[:, i].reshape(-1, 1) for i in range(num_nodes)]

        # Apply HSIC Lasso with the specified regularization
        if self.regularization == "l1":
            hsic = HSICLasso(lam=self.lam)
        elif self.regularization == "group":
            # Simple grouping - adjacent nodes
            groups = _create_node_groups(int(data.x.size(0)), data.edge_index)
            hsic = HSICGroupLasso(lam=self.lam, groups=groups)
        elif self.regularization == "fused":
            # Vectorized edge list creation
            edges = _edges_list(data.edge_index)
            hsic = HSICFusedLasso(lam=self.lam, mu=self.mu, edges=edges)
        else:
            raise ValueError(f"Unsupported regularization type: {self.regularization}")

        # Use positive class (Wheel: 1) probability for binary classification
        # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
        # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
        y = predictions.flatten()  # y is vector of wheel probabilities

        alpha = hsic.fit(X_list, y, kernel_type="delta")
        return alpha

    def explain_edges(
        self,
        data: Data,
        device: torch.device,
        num_samples: int = 200,
        num_remove: int = 3,
    ) -> np.ndarray:
        """
        Explain edge importance using edge perturbations.

        Mirrors explain_nodes but perturbs edges and computes importance per edge.

        """
        # Generate edge perturbations
        perturbed_graphs, edge_features = _edge_perturb(
            data, num_remove=num_remove, num_samples=num_samples,
            independent=(self.perturbation_type == PerturbationType.INDEPENDENT),
        )

        # Predictions
        predictions = _predict_graphs(self.model, perturbed_graphs, device)

        # Feature matrices per edge
        n_edges = edge_features.shape[1] if edge_features.ndim == 2 else 0
        if n_edges == 0:
            return np.array([])
        X_list = [edge_features[:, i].reshape(-1, 1) for i in range(n_edges)]

        # Target y (positive class probability)
        # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
        # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
        y = predictions.flatten()

        # Choose HSIC regularizer
        if self.regularization == "l1":
            hsic = HSICLasso(lam=self.lam)
        elif self.regularization == "group":
            # Build edge groups using incident nodes
            fr_u, to_u = undirected_edge_pairs(data.edge_index)
            groups = edge_groups_from_pairs(int(data.x.size(0)), fr_u, to_u)
            hsic = HSICGroupLasso(lam=self.lam, groups=groups)
        elif self.regularization == "fused":
            # Fused pairs among edges (line-graph adjacency)
            fr_u, to_u = undirected_edge_pairs(data.edge_index)
            fused_edges = edge_fused_pairs_from_pairs(int(data.x.size(0)), fr_u, to_u)
            hsic = HSICFusedLasso(lam=self.lam, mu=self.mu, edges=fused_edges)
        else:
            raise ValueError(f"Unsupported regularization type: {self.regularization}")

        alpha = hsic.fit(X_list, y, kernel_type="delta")
        return alpha


def random_explainer(data: Data, target: str = "nodes") -> np.ndarray:
    """
    Random baseline explainer that generates random importance scores.

    Args:
        data: Graph data to explain
        target: Target to explain ("nodes" or "edges")

    Returns:
        Random importance scores for nodes or edges

    Note:
        This serves as a baseline method for comparison with other explanation methods.

    Raises:
        ValueError: If an unsupported target type is specified

    """
    if target == "nodes":
        return np.random.rand(data.x.size(0))
    elif target == "edges":
        num_edges = data.edge_index.size(1) // 2  # Undirected
        return np.random.rand(num_edges)
    else:
        raise ValueError(f"Unsupported target type: {target}")


class QLIMEExplainer:
    """
    Quantum LIME (QLIME) explainer that uses sampling-based surrogate models
    to handle quantum measurement uncertainty.

    Based on the approach from "On the Interpretability of Quantum Neural Networks"
    by Lirandë Pira & Chris Ferrie.

    """

    def __init__(
        self,
        model: torch.nn.Module,
        surrogate_type: str = "logistic",  # "logistic", "hsic_l1", "hsic_group", "hsic_fused"
        regularization: str = "l1",  # "l1", "group", or "fused"
        lam: float = 1e-3,
        mu: float = 1e-3,
        perturbation_type: PerturbationType = PerturbationType.RANDOM,
        n_surrogates: int = 25,
        # local_region_size: float = 0.025,  # TODOLATER: Unused - maybe use with feature perturbation + add to docs.
        confidence_level: float = 0.9,
        verbose: bool = False,
    ):
        """
        Initialize QLIME explainer

        Args:
            model: Quantum neural network model to explain
            surrogate_type: Type of surrogate model ('logistic', 'hsic_l1', 'hsic_group', 'hsic_fused')
            regularization: Regularization for HSIC methods
            lam: L1 regularization parameter
            mu: Fused lasso regularization parameter
            perturbation_type: Strategy for generating graph perturbations
            n_surrogates: Number of surrogate models to train
            confidence_level: Confidence level for uncertainty quantification (0-1)
            verbose (bool): Whether to print progress messages

        """
        self.model = model
        self.surrogate_type = surrogate_type
        self.regularization = regularization
        self.lam = lam
        self.mu = mu
        self.perturbation_type = perturbation_type
        self.n_surrogates = n_surrogates
        # self.local_region_size = local_region_size
        self.confidence_level = confidence_level
        self.verbose = verbose

        # Storage for multiple explanations
        self.explanation_samples = []
        self.surrogate_accuracies = []

    def explain_nodes(
        self,
        data: Data,
        device: torch.device,
        num_samples: int = 200,
        num_remove: int = 2,
    ) -> Dict[str, np.ndarray]:
        """
        Generate QLIME node explanations with uncertainty quantification

        Args:
            data: Graph data to explain
            device: Device to run computations on
            num_samples: Number of perturbed samples per surrogate
            num_remove: Number of nodes to remove in each perturbation

        Returns:
            Dictionary containing:
            - 'mean_scores': Mean importance scores across all surrogates
            - 'variance': Variance of importance scores across surrogates
            - 'confidence_bounds': Upper and lower confidence bounds
            - 'individual_scores': All individual surrogate scores
            - 'surrogate_accuracies': Accuracy of each surrogate model

        """
        if self.verbose:
            print(f"Generating {self.n_surrogates} surrogate models...")

        all_scores = []
        surrogate_accuracies = []

        # Generate multiple surrogate models with different perturbations
        for i in range(self.n_surrogates):
            if (i + 1) % 5 == 0 and self.verbose:
                print(f"Training surrogate {i + 1}/{self.n_surrogates}")

            # Generate perturbations using the configured strategy
            perturbed_graphs, node_features = create_node_perturbations(
                data,
                perturbation_type=self.perturbation_type,
                num_remove=num_remove,
                num_samples=num_samples,
            )

            # Get model predictions with quantum measurement noise
            predictions = _predict_graphs(self.model, perturbed_graphs, device)

            # Train surrogate model
            scores, accuracy = self._train_surrogate_model(
                data, node_features, predictions
            )

            all_scores.append(scores)
            if accuracy is not None:
                surrogate_accuracies.append(accuracy)

        # Convert to numpy array for easier manipulation
        all_scores = np.array(all_scores)  # Shape: (n_surrogates, n_nodes)
        surrogate_accuracies = (
            np.array(surrogate_accuracies) if surrogate_accuracies else np.array([])
        )

        # Compute statistics
        mean_scores = np.mean(all_scores, axis=0)
        variance = np.var(all_scores, axis=0)
        std_scores = np.std(all_scores, axis=0)

        # Compute confidence bounds
        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100

        lower_bounds = np.percentile(all_scores, lower_percentile, axis=0)
        upper_bounds = np.percentile(all_scores, upper_percentile, axis=0)

        # Store results
        self.explanation_samples = all_scores
        self.surrogate_accuracies = surrogate_accuracies

        return {
            "mean_scores": mean_scores,
            "variance": variance,
            "std_scores": std_scores,
            "confidence_bounds": (lower_bounds, upper_bounds),
            "individual_scores": all_scores,
            "surrogate_accuracies": surrogate_accuracies,
        }

    def _train_surrogate_model(
        self, data: Data, node_features: np.ndarray, predictions: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Train a single surrogate model and return importance scores and accuracy

        Args:
            data (Data): Original graph data
            node_features (np.ndarray): Node presence features of shape (num_samples, num_nodes)
            predictions (np.ndarray): Model predictions of shape (num_samples, num_classes)

        Returns:
            Tuple[np.ndarray, float]: Tuple of (importance scores, surrogate accuracy)

        """
        num_nodes = data.x.size(0)

        if self.surrogate_type == "logistic":
            # Use logistic regression as surrogate
            surrogate = LogisticRegression(fit_intercept=True, C=1e5, max_iter=1000)

            # Use binary class probabilities (wheel class)
            # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
            # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
            y = predictions.flatten()

            # Ensure we have enough samples and valid shape
            if len(y) != node_features.shape[0]:
                raise Exception(
                    f"QLIMEExplainer._train_surrogate_model | Warning: Shape mismatch - predictions: {y.shape}, features: {node_features.shape}"
                )
                # print(
                #     f"Warning: Shape mismatch - predictions: {y.shape}, features: {node_features.shape}"
                # )
                # scores = np.zeros(num_nodes)
                # accuracy = None
                # return scores, accuracy

            # Convert to binary classification for training
            y_binary = (y > 0.5).astype(int)

            # Check if we have both classes for logistic regression
            unique_classes = np.unique(y_binary)
            if len(unique_classes) < 2:
                print(f"Warning: Only one class present in data: {unique_classes}")
                scores = np.zeros(num_nodes)
                accuracy = None
                return scores, accuracy

            try:
                surrogate.fit(node_features, y_binary)

                # Get feature importance (coefficients)
                scores = np.abs(surrogate.coef_[0])

                # Compute surrogate accuracy
                y_pred = surrogate.predict(node_features)
                accuracy = np.mean(y_pred == y_binary)

            except Exception as e:
                print(f"Warning: Logistic regression failed: {e}")
                scores = np.zeros(num_nodes)
                accuracy = None

        else:
            # Use HSIC-based surrogate
            scores, accuracy = self._train_hsic_surrogate(
                data, node_features, predictions
            )

        return scores, accuracy

    def _train_hsic_surrogate(
        self, data: Data, node_features: np.ndarray, predictions: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        """
        Train HSIC-based surrogate model

        """
        num_nodes = data.x.size(0)

        # Prepare feature matrices for HSIC
        X_list = [node_features[:, i].reshape(-1, 1) for i in range(num_nodes)]

        # Use positive class probability
        # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
        # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
        y = predictions.flatten()

        try:
            # Choose HSIC variant
            if self.surrogate_type == "hsic_l1":
                hsic = HSICLasso(lam=self.lam)
            elif self.surrogate_type == "hsic_group":
                groups = _create_node_groups(int(data.x.size(0)), data.edge_index)
                hsic = HSICGroupLasso(lam=self.lam, groups=groups)
            elif self.surrogate_type == "hsic_fused":
                edges = _edges_list(data.edge_index)
                hsic = HSICFusedLasso(lam=self.lam, mu=self.mu, edges=edges)
            else:
                raise ValueError(f"Unknown surrogate type: {self.surrogate_type}")

            # Train HSIC model
            alpha = hsic.fit(X_list, y, kernel_type="delta")
            scores = alpha
            accuracy = None  # HSIC methods don't provide accuracy metrics

        except Exception as e:
            print(f"Warning: HSIC surrogate failed: {e}")
            scores = np.zeros(num_nodes)
            accuracy = None

        return scores, accuracy

    def explain_edges(
        self,
        data: Data,
        device: torch.device,
        num_samples: int = 200,
        num_remove: int = 2,
    ) -> Dict[str, np.ndarray]:
        """
        QLIME explanation for edges with uncertainty quantification.

        Trains multiple surrogates over edge perturbations and aggregates statistics.

        """
        if self.verbose:
            print(f"Generating {self.n_surrogates} edge surrogates...")

        all_scores: List[np.ndarray] = []
        surrogate_accuracies: List[float] = []

        for i in range(self.n_surrogates):
            if (i + 1) % 5 == 0 and self.verbose:
                print(f"Training edge surrogate {i + 1}/{self.n_surrogates}")

            # Edge perturbations
            perturbed_graphs, edge_features = _edge_perturb(
                data, num_remove=num_remove, num_samples=num_samples,
                independent=(self.perturbation_type == PerturbationType.INDEPENDENT),
            )

            # Predictions
            predictions = _predict_graphs(self.model, perturbed_graphs, device)

            # Train surrogate on edge features
            scores, accuracy = self._train_edge_surrogate(
                data, edge_features, predictions
            )
            all_scores.append(scores)
            if accuracy is not None:
                surrogate_accuracies.append(accuracy)

        all_scores = np.array(all_scores)
        surrogate_accuracies = (
            np.array(surrogate_accuracies) if surrogate_accuracies else np.array([])
        )

        mean_scores = np.mean(all_scores, axis=0)
        variance = np.var(all_scores, axis=0)
        std_scores = np.std(all_scores, axis=0)

        alpha = 1 - self.confidence_level
        lower_percentile = (alpha / 2) * 100
        upper_percentile = (1 - alpha / 2) * 100
        lower_bounds = np.percentile(all_scores, lower_percentile, axis=0)
        upper_bounds = np.percentile(all_scores, upper_percentile, axis=0)

        self.explanation_samples = all_scores
        self.surrogate_accuracies = surrogate_accuracies

        return {
            "mean_scores": mean_scores,
            "variance": variance,
            "std_scores": std_scores,
            "confidence_bounds": (lower_bounds, upper_bounds),
            "individual_scores": all_scores,
            "surrogate_accuracies": surrogate_accuracies,
        }

    def _train_edge_surrogate(
        self, data: Data, edge_features: np.ndarray, predictions: np.ndarray
    ) -> Tuple[np.ndarray, Optional[float]]:
        """Train a surrogate for edge features, supporting logistic and HSIC variants."""
        n_edges = edge_features.shape[1] if edge_features.ndim == 2 else 0
        if n_edges == 0:
            return np.array([]), None

        if self.surrogate_type == "logistic":
            surrogate = LogisticRegression(fit_intercept=True, C=1e5, max_iter=1000)
            # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
            # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
            y = predictions.flatten()

            if len(y) != edge_features.shape[0]:
                # print(
                #     f"Warning: Shape mismatch - predictions: {y.shape}, features: {edge_features.shape}"
                # )
                # return np.zeros(n_edges), None
                raise Exception(
                    f"QLIMEExplainer._train_edge_surrogate | Warning: Shape mismatch - predictions: {y.shape}, features: {edge_features.shape}"
                )

            y_binary = (y > 0.5).astype(int)
            unique_classes = np.unique(y_binary)
            if len(unique_classes) < 2:
                print(f"Warning: Only one class present in data: {unique_classes}")
                return np.zeros(n_edges), None

            try:
                surrogate.fit(edge_features, y_binary)
                scores = np.abs(surrogate.coef_[0])
                y_pred = surrogate.predict(edge_features)
                accuracy = float(np.mean(y_pred == y_binary))
            except Exception as e:
                print(f"Warning: Logistic regression (edges) failed: {e}")
                scores = np.zeros(n_edges)
                accuracy = None
            return scores, accuracy

        # HSIC-based variants
        # Prepare features per edge
        X_list = [edge_features[:, i].reshape(-1, 1) for i in range(n_edges)]
        # NOTE: This is for BCEWithLogitsLoss & (mlp_n_outputs=1) & no output Sigmoid() in aggregator
        # Since mlp_n_outputs=1, predictions are already sigmoid probabilities
        y = predictions.flatten()

        try:
            if self.surrogate_type == "hsic_l1":
                hsic = HSICLasso(lam=self.lam)
            elif self.surrogate_type == "hsic_group":
                fr_u, to_u = undirected_edge_pairs(data.edge_index)
                groups = edge_groups_from_pairs(int(data.x.size(0)), fr_u, to_u)
                hsic = HSICGroupLasso(lam=self.lam, groups=groups)
            elif self.surrogate_type == "hsic_fused":
                fr_u, to_u = undirected_edge_pairs(data.edge_index)
                fused_edges = edge_fused_pairs_from_pairs(
                    int(data.x.size(0)), fr_u, to_u
                )
                hsic = HSICFusedLasso(lam=self.lam, mu=self.mu, edges=fused_edges)
            else:
                raise ValueError(f"Unknown surrogate type: {self.surrogate_type}")

            alpha = hsic.fit(X_list, y, kernel_type="delta")
            return alpha, None
        except Exception as e:
            print(f"Warning: HSIC edge surrogate failed: {e}")
            return np.zeros(n_edges), None

    def compute_confidence_metrics(
        self, explanation_results: Dict[str, np.ndarray], target_nodes: List[int]
    ) -> Dict[str, float]:
        # CHECK: Add more metrics - TopK etc.
        """
        Compute confidence metrics that correlate with presence of relevant nodes

        Args:
            explanation_results: Results from explain_nodes()
            target_nodes: Ground truth important nodes

        Returns:
            Dictionary of confidence metrics

        """
        mean_scores = explanation_results["mean_scores"]
        variance = explanation_results["variance"]
        std_scores = explanation_results["std_scores"]
        individual_scores = explanation_results["individual_scores"]

        # 1. Mean confidence of target nodes
        target_confidence = np.mean(mean_scores[target_nodes]) if target_nodes else 0.0

        # 2. Uncertainty of target nodes (lower is better)
        target_uncertainty = np.mean(variance[target_nodes]) if target_nodes else 1.0

        # 3. Signal-to-noise ratio for target nodes
        target_snr = (
            target_confidence / (np.mean(std_scores[target_nodes]) + 1e-10)
            if target_nodes
            else 0.0
        )

        # 4. Consensus across surrogates (how often target nodes are in top-k)
        consensus_scores = []
        if target_nodes and len(individual_scores) > 0:
            for target in target_nodes:
                # Count how often this target is in top-k across surrogates
                k = min(3, len(mean_scores))
                in_topk_count = 0
                for surrogate_scores in individual_scores:
                    top_k_indices = np.argsort(surrogate_scores)[-k:]
                    if target in top_k_indices:
                        in_topk_count += 1
                consensus_scores.append(in_topk_count / len(individual_scores))

        consensus = np.mean(consensus_scores) if consensus_scores else 0.0

        # 5. Relative importance (how much higher are targets vs others)
        if target_nodes:
            non_target_nodes = [
                i for i in range(len(mean_scores)) if i not in target_nodes
            ]
            target_mean = np.mean(mean_scores[target_nodes])
            non_target_mean = (
                np.mean(mean_scores[non_target_nodes]) if non_target_nodes else 0.0
            )
            relative_importance = target_mean / (non_target_mean + 1e-10)
        else:
            relative_importance = 1.0

        return {
            "target_confidence": target_confidence,
            "target_uncertainty": target_uncertainty,
            "target_snr": target_snr,
            "consensus": consensus,
            "relative_importance": relative_importance,
            "surrogate_accuracy_mean": np.mean(
                explanation_results["surrogate_accuracies"]
            )
            if len(explanation_results["surrogate_accuracies"]) > 0
            else None,
            "surrogate_accuracy_std": np.std(
                explanation_results["surrogate_accuracies"]
            )
            if len(explanation_results["surrogate_accuracies"]) > 0
            else None,
        }
