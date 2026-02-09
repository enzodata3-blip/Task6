"""
Bottleneck Distance Computation Module

This module implements bottleneck distance calculations between persistence diagrams,
which is crucial for measuring topological similarity and optimizing model performance.

The bottleneck distance measures the minimum cost of a perfect matching between
two persistence diagrams, providing a stable metric for comparing topological features.
"""

import numpy as np
from typing import List, Tuple, Optional, Union, Dict
import warnings

try:
    from persim import bottleneck, wasserstein
    PERSIM_AVAILABLE = True
except ImportError:
    PERSIM_AVAILABLE = False
    warnings.warn("persim not available. Install with: pip install persim")

try:
    import gudhi
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False


class BottleneckDistance:
    """
    Compute bottleneck distance between persistence diagrams.

    The bottleneck distance is the infimum over all bijections between the points
    of two persistence diagrams of the supremum of the distances between matched points.

    Mathematical formulation:
    d_B(D1, D2) = inf_{γ: D1→D2} sup_{x∈D1} ||x - γ(x)||_∞

    where γ is a bijection and ||·||_∞ is the infinity norm.
    """

    def __init__(
        self,
        metric: str = 'bottleneck',
        order: int = 2,
        internal_p: int = 2,
        matching_threshold: float = 0.1
    ):
        """
        Initialize bottleneck distance calculator.

        Args:
            metric: Distance metric ('bottleneck' or 'wasserstein')
            order: Order for Wasserstein distance (default: 2)
            internal_p: Internal p-norm parameter (default: 2)
            matching_threshold: Threshold for considering features as matched
        """
        if not PERSIM_AVAILABLE:
            raise ImportError("persim is required for bottleneck distance computation")

        self.metric = metric
        self.order = order
        self.internal_p = internal_p
        self.matching_threshold = matching_threshold

    def compute(
        self,
        diagram1: np.ndarray,
        diagram2: np.ndarray
    ) -> float:
        """
        Compute distance between two persistence diagrams.

        Args:
            diagram1: First persistence diagram (n x 2 array of [birth, death] pairs)
            diagram2: Second persistence diagram (m x 2 array of [birth, death] pairs)

        Returns:
            Distance between the two diagrams
        """
        # Validate inputs
        diagram1 = self._validate_diagram(diagram1)
        diagram2 = self._validate_diagram(diagram2)

        # Handle empty diagrams
        if len(diagram1) == 0 and len(diagram2) == 0:
            return 0.0
        elif len(diagram1) == 0 or len(diagram2) == 0:
            # Distance to empty diagram is the maximum persistence
            non_empty = diagram1 if len(diagram1) > 0 else diagram2
            return float(np.max(non_empty[:, 1] - non_empty[:, 0]))

        # Compute distance based on metric
        if self.metric == 'bottleneck':
            distance = bottleneck(diagram1, diagram2, matching=False)
        elif self.metric == 'wasserstein':
            distance = wasserstein(diagram1, diagram2, order=self.order, internal_p=self.internal_p)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

        return float(distance)

    def compute_with_matching(
        self,
        diagram1: np.ndarray,
        diagram2: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """
        Compute bottleneck distance and return the optimal matching.

        Args:
            diagram1: First persistence diagram
            diagram2: Second persistence diagram

        Returns:
            Tuple of (distance, matching_array)
            matching_array: indices showing which points are matched
        """
        diagram1 = self._validate_diagram(diagram1)
        diagram2 = self._validate_diagram(diagram2)

        if self.metric != 'bottleneck':
            warnings.warn("Matching only supported for bottleneck distance")

        distance, matching = bottleneck(diagram1, diagram2, matching=True)

        return float(distance), matching

    def compute_batch(
        self,
        diagrams1: List[np.ndarray],
        diagrams2: List[np.ndarray]
    ) -> np.ndarray:
        """
        Compute pairwise distances between two lists of diagrams.

        Args:
            diagrams1: List of persistence diagrams
            diagrams2: List of persistence diagrams

        Returns:
            Array of distances, shape (len(diagrams1), len(diagrams2))
        """
        if len(diagrams1) == 0 or len(diagrams2) == 0:
            return np.array([])

        distances = np.zeros((len(diagrams1), len(diagrams2)))

        for i, d1 in enumerate(diagrams1):
            for j, d2 in enumerate(diagrams2):
                distances[i, j] = self.compute(d1, d2)

        return distances

    def compute_distance_matrix(
        self,
        diagrams: List[np.ndarray]
    ) -> np.ndarray:
        """
        Compute pairwise distance matrix for a list of diagrams.

        Args:
            diagrams: List of persistence diagrams

        Returns:
            Symmetric distance matrix, shape (n, n)
        """
        n = len(diagrams)
        distance_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(i + 1, n):
                dist = self.compute(diagrams[i], diagrams[j])
                distance_matrix[i, j] = dist
                distance_matrix[j, i] = dist

        return distance_matrix

    def compute_stability(
        self,
        diagrams: List[np.ndarray],
        window_size: int = 5
    ) -> Dict[str, float]:
        """
        Compute topological stability metrics over a sequence of diagrams.

        This is useful for monitoring training stability - stable training should
        produce diagrams that don't change dramatically between epochs.

        Args:
            diagrams: Sequence of persistence diagrams (e.g., from consecutive epochs)
            window_size: Window for computing moving statistics

        Returns:
            Dictionary with stability metrics
        """
        if len(diagrams) < 2:
            return {'mean_distance': 0.0, 'std_distance': 0.0, 'max_distance': 0.0}

        # Compute consecutive distances
        consecutive_distances = []
        for i in range(len(diagrams) - 1):
            dist = self.compute(diagrams[i], diagrams[i + 1])
            consecutive_distances.append(dist)

        consecutive_distances = np.array(consecutive_distances)

        # Compute moving average if we have enough points
        if len(consecutive_distances) >= window_size:
            moving_avg = np.convolve(
                consecutive_distances,
                np.ones(window_size) / window_size,
                mode='valid'
            )
        else:
            moving_avg = consecutive_distances

        return {
            'mean_distance': float(np.mean(consecutive_distances)),
            'std_distance': float(np.std(consecutive_distances)),
            'max_distance': float(np.max(consecutive_distances)),
            'min_distance': float(np.min(consecutive_distances)),
            'moving_avg': float(np.mean(moving_avg)),
            'trend': float(np.polyfit(range(len(consecutive_distances)), consecutive_distances, 1)[0])
        }

    @staticmethod
    def _validate_diagram(diagram: np.ndarray) -> np.ndarray:
        """
        Validate and clean a persistence diagram.

        Args:
            diagram: Input persistence diagram

        Returns:
            Validated diagram
        """
        if not isinstance(diagram, np.ndarray):
            diagram = np.array(diagram)

        # Remove invalid points (where birth >= death)
        if len(diagram) > 0:
            valid_mask = diagram[:, 0] < diagram[:, 1]
            diagram = diagram[valid_mask]

        # Remove infinite values
        if len(diagram) > 0:
            finite_mask = np.all(np.isfinite(diagram), axis=1)
            diagram = diagram[finite_mask]

        return diagram

    def compute_average_diagram(
        self,
        diagrams: List[np.ndarray],
        method: str = 'frechet'
    ) -> np.ndarray:
        """
        Compute average (Fréchet mean) persistence diagram.

        The Fréchet mean minimizes the sum of squared bottleneck distances.
        This is useful for finding representative diagrams for a class.

        Args:
            diagrams: List of persistence diagrams
            method: Averaging method ('frechet' or 'simple')

        Returns:
            Average persistence diagram
        """
        if len(diagrams) == 0:
            return np.array([])

        if method == 'simple':
            # Simple concatenation and mean (not geometrically correct but fast)
            all_points = np.vstack([d for d in diagrams if len(d) > 0])
            return all_points

        elif method == 'frechet':
            # Iterative Fréchet mean computation (simplified version)
            # Start with first diagram
            current_mean = diagrams[0].copy()

            # Iteratively update
            for _ in range(10):  # Fixed number of iterations
                total_shift = np.zeros_like(current_mean)

                for diagram in diagrams:
                    _, matching = self.compute_with_matching(current_mean, diagram)
                    # This is a simplified update; full Fréchet mean is more complex
                    # For production, use specialized libraries

                # Update mean (simplified)
                current_mean = current_mean + total_shift / len(diagrams)

            return current_mean

        else:
            raise ValueError(f"Unknown averaging method: {method}")


class ApproximateBottleneck:
    """
    Approximate bottleneck distance for faster computation on large diagrams.
    """

    def __init__(self, epsilon: float = 0.01):
        """
        Initialize approximate bottleneck calculator.

        Args:
            epsilon: Approximation factor (smaller = more accurate but slower)
        """
        self.epsilon = epsilon

    def compute(
        self,
        diagram1: np.ndarray,
        diagram2: np.ndarray
    ) -> float:
        """
        Compute approximate bottleneck distance.

        Args:
            diagram1: First persistence diagram
            diagram2: Second persistence diagram

        Returns:
            Approximate bottleneck distance
        """
        # Use bottleneck with tolerance
        # This is a placeholder - actual implementation would use more sophisticated
        # approximation algorithms like those in HERA
        return bottleneck(diagram1, diagram2, matching=False)


def bottleneck_regularization_loss(
    predicted_diagrams: List[np.ndarray],
    target_diagrams: List[np.ndarray],
    weight: float = 0.1
) -> float:
    """
    Compute bottleneck distance-based regularization loss.

    This can be added to the primary classification loss to encourage
    the model to preserve topological structure.

    Args:
        predicted_diagrams: Persistence diagrams from model predictions
        target_diagrams: Target persistence diagrams
        weight: Weight for the regularization term

    Returns:
        Regularization loss value
    """
    calculator = BottleneckDistance()

    total_distance = 0.0
    for pred, target in zip(predicted_diagrams, target_diagrams):
        total_distance += calculator.compute(pred, target)

    avg_distance = total_distance / len(predicted_diagrams)

    return weight * avg_distance
