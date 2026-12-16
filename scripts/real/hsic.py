import numpy as np
import cvxpy as cp
from typing import List, Sequence, Optional, Tuple

EPS = 1.0e-09


def _centering(A: np.ndarray) -> np.ndarray:
    """
    Center matrix using more efficient approach from StGLIME repo

    Args:
        A (np.ndarray): Input square kernel matrix of shape (n, n)

    Returns:
        np.ndarray: Centered matrix of shape (n, n)

    """
    HA = A - np.mean(A, axis=0, keepdims=True)
    HAH: np.ndarray = HA - np.mean(HA, axis=1, keepdims=True)
    return HAH


def _normalize(A: np.ndarray) -> np.ndarray:
    """
    Normalize matrix using Frobenius norm

    Args:
        A (np.ndarray): Matrix to normalize

    Returns:
        np.ndarray: Frobenius-normalized matrix

    """
    nA: np.ndarray = A / (
        np.linalg.norm(A, ord="fro", axis=(0, 1), keepdims=True) + EPS
    )
    return nA


def gaussian_kernel(X: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """
    Compute Gaussian kernel matrix using vectorized operations

    Args:
        X (np.ndarray): Input data of shape (n,) or (n, d)
        sigma (float): Gaussian bandwidth

    Returns:
        np.ndarray: Kernel matrix of shape (n, n)

    """
    if X.ndim == 1:
        X = X[:, np.newaxis]

    n, d = X.shape

    # Vectorized distance computation using broadcasting
    # X.reshape(1, n, d) - X.reshape(n, 1, d) creates all pairwise differences
    dist = X.reshape(1, n, d) - X.reshape(n, 1, d)
    # Compute squared L2 distances
    dist_squared = np.sum(dist**2, axis=2)
    # Compute Gaussian kernel
    K = np.exp(-dist_squared / (2 * sigma**2))

    return K


def delta_kernel(X: np.ndarray) -> np.ndarray:
    """
    Compute delta kernel matrix for binary/categorical features using vectorized operations

    Args:
        X (np.ndarray): Input data of shape (n,) or (n, d)

    Returns:
        np.ndarray: Delta kernel matrix of shape (n, n) where K[i,j]=1 if rows equal else 0

    """
    if X.ndim == 1:
        X = X[:, np.newaxis]

    n, d = X.shape

    # Vectorized computation using broadcasting
    diff = X.reshape(1, n, d) - X.reshape(n, 1, d)
    # Convert to boolean then to float (1 if equal, 0 if different)
    K = (~diff.astype(bool)).all(axis=2).astype(float)

    return K


def center_kernel(K: np.ndarray) -> np.ndarray:
    """
    Center kernel matrix using efficient approach from StGLIME repo

    Args:
        K (np.ndarray): Input kernel matrix (n, n)

    Returns:
        np.ndarray: Centered and normalized kernel matrix (n, n)

    """
    # Center using the efficient _centering function
    K_centered = _centering(K)

    # Normalize using the efficient _normalize function
    K_normalized = _normalize(K_centered)

    return K_normalized


class HSICLasso:
    def __init__(self, lam: float = 1e-3):
        self.lam = lam
        self.alpha: Optional[np.ndarray] = None

    def fit(
        self, X_list: Sequence[np.ndarray], y: np.ndarray, kernel_type: str = "gaussian"
    ) -> np.ndarray:
        """
        Fit HSIC Lasso

        Args:
            X_list (Sequence[np.ndarray]): List/sequence of feature arrays, each of shape (n,) or (n, d)
            y (np.ndarray): Target array of shape (n,)
            kernel_type (str): 'gaussian' or 'delta'

        Returns:
            np.ndarray: Learned non-negative coefficients of shape (n_features,)

        """
        n_features = len(X_list)

        # Compute target kernel
        y_reshaped = y.reshape(-1, 1)
        L = gaussian_kernel(y_reshaped, sigma=1.0)
        L = center_kernel(L)

        # Compute feature kernels
        K_list: List[np.ndarray] = []
        for X in X_list:
            if kernel_type == "gaussian":
                K = gaussian_kernel(X, sigma=1.0)
            else:  # delta
                K = delta_kernel(X)
            K = center_kernel(K)
            K_list.append(K)

        # HSIC Lasso optimization
        alpha = cp.Variable(n_features, nonneg=True)

        # Objective: ||L - sum(alpha_i * K_i)||_F^2 + lambda * ||alpha||_1
        K_sum = sum([alpha[i] * K_list[i] for i in range(n_features)])
        objective = cp.Minimize(
            0.5 * cp.norm(L - K_sum, "fro") ** 2 + self.lam * cp.norm(alpha, 1)
        )

        prob = cp.Problem(objective)
        # cvxpy's default (CLARABEL) fails on a small fraction of fits and raised
        # SolverError, which previously killed whole runs (12 skipped fits in the
        # QM9 explanations, and the complexity sweeps). Fall back to SCS, the
        # solver HSICGroupLasso already uses, and record which one produced the
        # answer. When the default succeeds the result is unchanged.
        self.solver_used = None
        try:
            prob.solve(verbose=False)
            self.solver_used = "default"
        except Exception:
            prob.solve(solver=cp.SCS, eps=1e-4, max_iters=5000, verbose=False)
            self.solver_used = "SCS"
        if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) or alpha.value is None:
            prob.solve(solver=cp.SCS, eps=1e-4, max_iters=5000, verbose=False)
            self.solver_used = "SCS"

        self.alpha = alpha.value if alpha.value is not None else np.zeros(n_features)
        return self.alpha


class HSICGroupLasso(HSICLasso):
    def __init__(
        self, lam: float = 1e-3, groups: Optional[Sequence[Sequence[int]]] = None
    ):
        super().__init__(lam)
        self.groups = groups

    def fit(
        self, X_list: Sequence[np.ndarray], y: np.ndarray, kernel_type: str = "gaussian"
    ) -> np.ndarray:
        """
        Fit HSIC Group Lasso

        Args:
            X_list (Sequence[np.ndarray]): List of feature arrays
            y (np.ndarray): Target array
            kernel_type (str): 'gaussian' or 'delta'

        Returns:
            np.ndarray: Learned non-negative coefficients

        """
        n_features = len(X_list)

        # Compute kernels same as HSIC Lasso
        y_reshaped = y.reshape(-1, 1)
        L = gaussian_kernel(y_reshaped, sigma=1.0)
        L = center_kernel(L)

        K_list: List[np.ndarray] = []
        for X in X_list:
            if kernel_type == "gaussian":
                K = gaussian_kernel(X, sigma=1.0)
            else:
                K = delta_kernel(X)
            K = center_kernel(K)
            K_list.append(K)

        # Group Lasso optimization
        alpha = cp.Variable(n_features, nonneg=True)

        K_sum = sum([alpha[i] * K_list[i] for i in range(n_features)])

        # Group regularization
        group_penalty = 0
        if self.groups is not None:
            for group in self.groups:
                group_penalty += cp.norm(alpha[group], 2)
        else:
            group_penalty = cp.norm(alpha, 1)  # Fallback to L1

        objective = cp.Minimize(
            0.5 * cp.norm(L - K_sum, "fro") ** 2 + self.lam * group_penalty
        )

        prob = cp.Problem(objective)
        prob.solve(verbose=False, solver=cp.SCS, eps=1e-4, max_iters=5000)

        if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            raise RuntimeError(f"Solver failed with status: {prob.status}")

        self.alpha = alpha.value if alpha.value is not None else np.zeros(n_features)
        return self.alpha


class HSICFusedLasso(HSICLasso):
    def __init__(
        self,
        lam: float = 1e-3,
        mu: float = 1e-3,
        edges: Optional[Sequence[Tuple[int, int]]] = None,
    ):
        super().__init__(lam)
        self.mu = mu
        self.edges = edges

    def fit(
        self, X_list: Sequence[np.ndarray], y: np.ndarray, kernel_type: str = "gaussian"
    ) -> np.ndarray:
        """
        Fit HSIC Fused Lasso

        Args:
            X_list (Sequence[np.ndarray]): List of feature arrays
            y (np.ndarray): Target array
            kernel_type (str): 'gaussian' or 'delta'

        Returns:
            np.ndarray: Learned non-negative coefficients

        """
        n_features = len(X_list)

        # Compute kernels same as HSIC Lasso
        y_reshaped = y.reshape(-1, 1)
        L = gaussian_kernel(y_reshaped, sigma=1.0)
        L = center_kernel(L)

        K_list: List[np.ndarray] = []
        for X in X_list:
            if kernel_type == "gaussian":
                K = gaussian_kernel(X, sigma=1.0)
            else:
                K = delta_kernel(X)
            K = center_kernel(K)
            K_list.append(K)

        # Fused Lasso optimization
        alpha = cp.Variable(n_features, nonneg=True)

        K_sum = sum([alpha[i] * K_list[i] for i in range(n_features)])

        # Fused penalty
        fused_penalty = 0
        if self.edges is not None:
            for u, v in self.edges:
                if u < n_features and v < n_features:
                    fused_penalty += cp.abs(alpha[u] - alpha[v])

        objective = cp.Minimize(
            0.5 * cp.norm(L - K_sum, "fro") ** 2
            + self.lam * cp.norm(alpha, 1)
            + self.mu * fused_penalty
        )

        prob = cp.Problem(objective)
        prob.solve(solver=cp.SCS, verbose=False, eps=1e-4, max_iters=5000)

        if prob.status not in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
            raise RuntimeError(f"Fused Lasso solver failed with status: {prob.status}")

        self.alpha = alpha.value if alpha.value is not None else np.zeros(n_features)
        return self.alpha
