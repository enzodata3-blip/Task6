"""
Topology-Informed Optimization Module

This module implements optimization strategies that use bottleneck distance
and other topological metrics to guide model training and hyperparameter selection.

The key insight: Models should not only maximize classification accuracy but also
preserve important topological structures in the data.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
import warnings

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topology.bottleneck_distance import BottleneckDistance
from topology.persistent_homology import PersistentHomologyComputer


class TopologyOptimizer:
    """
    Optimize model training using topological constraints.

    This class provides methods to:
    1. Compute topological loss terms
    2. Monitor topological stability during training
    3. Guide hyperparameter selection based on topology preservation
    """

    def __init__(
        self,
        bottleneck_weight: float = 0.1,
        use_target_diagram: bool = False,
        target_diagrams: Optional[Dict[str, Dict[int, np.ndarray]]] = None,
        stability_window: int = 5,
        max_bottleneck_change: float = 0.5
    ):
        """
        Initialize topology optimizer.

        Args:
            bottleneck_weight: Weight for bottleneck distance in loss function
            use_target_diagram: Whether to use target persistence diagrams
            target_diagrams: Target diagrams for each class (if using)
            stability_window: Window size for monitoring stability
            max_bottleneck_change: Maximum allowed bottleneck distance change
        """
        self.bottleneck_weight = bottleneck_weight
        self.use_target_diagram = use_target_diagram
        self.target_diagrams = target_diagrams or {}
        self.stability_window = stability_window
        self.max_bottleneck_change = max_bottleneck_change

        # Bottleneck distance calculator
        self.bottleneck_calculator = BottleneckDistance()

        # History tracking
        self.diagram_history = []
        self.loss_history = []
        self.stability_metrics = []

    def compute_topological_loss(
        self,
        predicted_diagrams: List[Dict[int, np.ndarray]],
        target_diagrams: Optional[List[Dict[int, np.ndarray]]] = None,
        class_labels: Optional[List[int]] = None
    ) -> float:
        """
        Compute topological regularization loss.

        This loss encourages the model to preserve topological structures.

        Args:
            predicted_diagrams: Persistence diagrams from model predictions
            target_diagrams: Target persistence diagrams (optional)
            class_labels: Class labels for each sample (for class-specific targets)

        Returns:
            Topological loss value
        """
        if not self.use_target_diagram or target_diagrams is None:
            # Use consistency loss (diagrams should be similar within batch)
            return self._compute_consistency_loss(predicted_diagrams)

        # Use target-based loss
        total_loss = 0.0
        count = 0

        for i, pred_diag in enumerate(predicted_diagrams):
            if target_diagrams is not None and i < len(target_diagrams):
                target_diag = target_diagrams[i]
            elif class_labels is not None and self.target_diagrams:
                # Use class-specific target
                class_label = class_labels[i]
                target_diag = self.target_diagrams.get(str(class_label))
                if target_diag is None:
                    continue
            else:
                continue

            # Compute bottleneck distance for each dimension
            for dim in pred_diag.keys():
                if dim in target_diag:
                    distance = self.bottleneck_calculator.compute(
                        pred_diag[dim],
                        target_diag[dim]
                    )
                    total_loss += distance
                    count += 1

        if count == 0:
            return 0.0

        avg_loss = total_loss / count
        return self.bottleneck_weight * avg_loss

    def _compute_consistency_loss(
        self,
        diagrams: List[Dict[int, np.ndarray]]
    ) -> float:
        """
        Compute consistency loss - encourages similar diagrams within batch.

        Args:
            diagrams: List of persistence diagrams

        Returns:
            Consistency loss
        """
        if len(diagrams) < 2:
            return 0.0

        total_distance = 0.0
        count = 0

        # Compute pairwise distances
        for i in range(len(diagrams)):
            for j in range(i + 1, len(diagrams)):
                for dim in diagrams[i].keys():
                    if dim in diagrams[j]:
                        distance = self.bottleneck_calculator.compute(
                            diagrams[i][dim],
                            diagrams[j][dim]
                        )
                        total_distance += distance
                        count += 1

        if count == 0:
            return 0.0

        # Return average distance (lower is better - more consistent)
        avg_distance = total_distance / count
        return self.bottleneck_weight * avg_distance

    def update_stability_metrics(
        self,
        current_diagrams: List[Dict[int, np.ndarray]],
        epoch: int
    ) -> Dict[str, float]:
        """
        Update and compute topological stability metrics.

        Stable training should show gradual, consistent changes in topology.
        Sudden large changes may indicate instability or poor learning.

        Args:
            current_diagrams: Current epoch's persistence diagrams
            epoch: Current epoch number

        Returns:
            Dictionary of stability metrics
        """
        # Store current diagrams
        self.diagram_history.append(current_diagrams)

        # Keep only recent history
        if len(self.diagram_history) > self.stability_window:
            self.diagram_history = self.diagram_history[-self.stability_window:]

        # Compute stability metrics
        if len(self.diagram_history) < 2:
            return {
                'mean_change': 0.0,
                'std_change': 0.0,
                'max_change': 0.0,
                'is_stable': True
            }

        # Compute average diagrams for consecutive epochs
        prev_avg = self._compute_average_diagram(self.diagram_history[-2])
        curr_avg = self._compute_average_diagram(self.diagram_history[-1])

        # Compute bottleneck distance between averaged diagrams
        changes = []
        for dim in prev_avg.keys():
            if dim in curr_avg:
                distance = self.bottleneck_calculator.compute(
                    prev_avg[dim],
                    curr_avg[dim]
                )
                changes.append(distance)

        if len(changes) == 0:
            return {
                'mean_change': 0.0,
                'std_change': 0.0,
                'max_change': 0.0,
                'is_stable': True
            }

        changes = np.array(changes)

        metrics = {
            'mean_change': float(np.mean(changes)),
            'std_change': float(np.std(changes)),
            'max_change': float(np.max(changes)),
            'is_stable': float(np.max(changes)) < self.max_bottleneck_change
        }

        self.stability_metrics.append(metrics)

        return metrics

    def _compute_average_diagram(
        self,
        diagrams: List[Dict[int, np.ndarray]]
    ) -> Dict[int, np.ndarray]:
        """
        Compute average persistence diagram from a list.

        Args:
            diagrams: List of persistence diagrams

        Returns:
            Average diagram
        """
        if len(diagrams) == 0:
            return {}

        # Get all dimensions
        all_dims = set()
        for diag in diagrams:
            all_dims.update(diag.keys())

        avg_diagram = {}

        for dim in all_dims:
            # Collect all points for this dimension
            all_points = []
            for diag in diagrams:
                if dim in diag and len(diag[dim]) > 0:
                    all_points.append(diag[dim])

            if len(all_points) > 0:
                # Simple averaging: concatenate all points
                # (More sophisticated: Fréchet mean, but computationally expensive)
                avg_diagram[dim] = np.vstack(all_points)

        return avg_diagram

    def check_early_stopping(
        self,
        patience: int = 10,
        min_delta: float = 0.001
    ) -> bool:
        """
        Check if training should stop based on topological stability.

        Stop if topology has stabilized (bottleneck distance changes are small).

        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to consider as improvement

        Returns:
            True if should stop, False otherwise
        """
        if len(self.stability_metrics) < patience:
            return False

        recent_metrics = self.stability_metrics[-patience:]

        # Check if all recent changes are below threshold
        all_stable = all(
            m['mean_change'] < min_delta
            for m in recent_metrics
        )

        return all_stable

    def compute_class_prototypes(
        self,
        diagrams: List[Dict[int, np.ndarray]],
        labels: List[int]
    ) -> Dict[int, Dict[int, np.ndarray]]:
        """
        Compute prototype persistence diagrams for each class.

        These can be used as targets for topology-aware training.

        Args:
            diagrams: List of persistence diagrams
            labels: Class labels

        Returns:
            Dictionary mapping class label to prototype diagram
        """
        unique_labels = np.unique(labels)

        prototypes = {}

        for label in unique_labels:
            # Get diagrams for this class
            class_indices = np.where(np.array(labels) == label)[0]
            class_diagrams = [diagrams[i] for i in class_indices]

            # Compute average diagram
            prototypes[int(label)] = self._compute_average_diagram(class_diagrams)

        return prototypes

    def evaluate_topology_preservation(
        self,
        original_diagrams: List[Dict[int, np.ndarray]],
        transformed_diagrams: List[Dict[int, np.ndarray]]
    ) -> Dict[str, float]:
        """
        Evaluate how well a transformation preserves topology.

        This is useful for evaluating:
        - Data augmentation strategies
        - Feature extraction methods
        - Model architectures

        Args:
            original_diagrams: Diagrams from original data
            transformed_diagrams: Diagrams from transformed data

        Returns:
            Dictionary of preservation metrics
        """
        if len(original_diagrams) != len(transformed_diagrams):
            raise ValueError("Number of diagrams must match")

        distances = []

        for orig, trans in zip(original_diagrams, transformed_diagrams):
            for dim in orig.keys():
                if dim in trans:
                    distance = self.bottleneck_calculator.compute(
                        orig[dim],
                        trans[dim]
                    )
                    distances.append(distance)

        if len(distances) == 0:
            return {
                'mean_distance': 0.0,
                'std_distance': 0.0,
                'max_distance': 0.0,
                'preservation_score': 1.0
            }

        distances = np.array(distances)

        # Preservation score: 1 / (1 + mean_distance)
        preservation_score = 1.0 / (1.0 + np.mean(distances))

        return {
            'mean_distance': float(np.mean(distances)),
            'std_distance': float(np.std(distances)),
            'max_distance': float(np.max(distances)),
            'min_distance': float(np.min(distances)),
            'preservation_score': float(preservation_score)
        }


class TopologyAwareHyperparameterOptimizer:
    """
    Hyperparameter optimization using topological metrics.

    This class extends traditional hyperparameter optimization by considering
    topological structure preservation as an additional objective.
    """

    def __init__(
        self,
        primary_metric: str = 'accuracy',
        topology_weight: float = 0.3
    ):
        """
        Initialize topology-aware hyperparameter optimizer.

        Args:
            primary_metric: Primary metric to optimize (e.g., 'accuracy')
            topology_weight: Weight for topological objectives
        """
        self.primary_metric = primary_metric
        self.topology_weight = topology_weight

        self.bottleneck_calculator = BottleneckDistance()

    def compute_combined_objective(
        self,
        primary_score: float,
        topology_score: float
    ) -> float:
        """
        Compute combined objective balancing accuracy and topology preservation.

        Args:
            primary_score: Primary metric value (e.g., accuracy)
            topology_score: Topology preservation score

        Returns:
            Combined objective value (higher is better)
        """
        # Weighted combination
        combined = (
            (1 - self.topology_weight) * primary_score +
            self.topology_weight * topology_score
        )

        return combined

    def evaluate_hyperparameters(
        self,
        train_function: Callable,
        hyperparameters: Dict[str, Any],
        validation_data: Any,
        reference_diagrams: Optional[List[Dict[int, np.ndarray]]] = None
    ) -> Tuple[float, Dict[str, float]]:
        """
        Evaluate a set of hyperparameters using combined objective.

        Args:
            train_function: Function that trains model and returns results
            hyperparameters: Dictionary of hyperparameters to evaluate
            validation_data: Validation dataset
            reference_diagrams: Reference topology (optional)

        Returns:
            Tuple of (combined_score, metrics_dict)
        """
        # Train model with these hyperparameters
        results = train_function(hyperparameters, validation_data)

        primary_score = results[self.primary_metric]

        # Compute topology preservation score
        if 'diagrams' in results and reference_diagrams is not None:
            predicted_diagrams = results['diagrams']

            topology_optimizer = TopologyOptimizer()
            preservation_metrics = topology_optimizer.evaluate_topology_preservation(
                reference_diagrams,
                predicted_diagrams
            )

            topology_score = preservation_metrics['preservation_score']
        else:
            # If no topology info, only use primary metric
            topology_score = primary_score

        # Compute combined objective
        combined_score = self.compute_combined_objective(primary_score, topology_score)

        metrics = {
            'primary_score': primary_score,
            'topology_score': topology_score,
            'combined_score': combined_score
        }

        return combined_score, metrics


def create_topology_loss_function(
    classification_loss_fn: Callable,
    topology_weight: float = 0.1,
    target_diagrams: Optional[Dict] = None
):
    """
    Factory function to create combined classification + topology loss.

    Args:
        classification_loss_fn: Standard classification loss function
        topology_weight: Weight for topological term
        target_diagrams: Target persistence diagrams (optional)

    Returns:
        Combined loss function
    """
    topology_optimizer = TopologyOptimizer(
        bottleneck_weight=topology_weight,
        target_diagrams=target_diagrams
    )

    def combined_loss(y_pred, y_true, diagrams=None):
        """
        Combined loss function.

        Args:
            y_pred: Predicted labels
            y_true: True labels
            diagrams: Persistence diagrams (optional)

        Returns:
            Total loss
        """
        # Classification loss
        class_loss = classification_loss_fn(y_pred, y_true)

        # Topological loss
        if diagrams is not None:
            topo_loss = topology_optimizer.compute_topological_loss(diagrams)
        else:
            topo_loss = 0.0

        return class_loss + topo_loss

    return combined_loss
