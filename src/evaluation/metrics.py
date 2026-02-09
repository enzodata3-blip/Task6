"""
Comprehensive Evaluation Metrics Module

This module combines traditional classification metrics with topological metrics
to provide a complete picture of model performance.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report
)

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topology.bottleneck_distance import BottleneckDistance


class ComprehensiveEvaluator:
    """
    Evaluate model performance using both traditional and topological metrics.
    """

    def __init__(
        self,
        class_names: Optional[List[str]] = None,
        compute_per_class: bool = True
    ):
        """
        Initialize evaluator.

        Args:
            class_names: Names of classes for reporting
            compute_per_class: Whether to compute per-class metrics
        """
        self.class_names = class_names
        self.compute_per_class = compute_per_class

        self.bottleneck_calculator = BottleneckDistance()

    def evaluate_all(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        diagrams_true: Optional[List[Dict[int, np.ndarray]]] = None,
        diagrams_pred: Optional[List[Dict[int, np.ndarray]]] = None
    ) -> Dict[str, any]:
        """
        Compute all evaluation metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (optional)
            diagrams_true: True persistence diagrams (optional)
            diagrams_pred: Predicted persistence diagrams (optional)

        Returns:
            Dictionary of all metrics
        """
        metrics = {}

        # Traditional classification metrics
        metrics['classification'] = self.compute_classification_metrics(
            y_true, y_pred, y_prob
        )

        # Topological metrics
        if diagrams_true is not None and diagrams_pred is not None:
            metrics['topology'] = self.compute_topological_metrics(
                diagrams_true, diagrams_pred, y_true
            )

        # Combined score
        if 'topology' in metrics:
            metrics['combined_score'] = self._compute_combined_score(
                metrics['classification'],
                metrics['topology']
            )

        return metrics

    def compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, any]:
        """
        Compute traditional classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Prediction probabilities (optional)

        Returns:
            Dictionary of classification metrics
        """
        metrics = {}

        # Overall metrics
        metrics['accuracy'] = float(accuracy_score(y_true, y_pred))

        # Weighted metrics (handles class imbalance)
        metrics['precision_weighted'] = float(
            precision_score(y_true, y_pred, average='weighted', zero_division=0)
        )
        metrics['recall_weighted'] = float(
            recall_score(y_true, y_pred, average='weighted', zero_division=0)
        )
        metrics['f1_weighted'] = float(
            f1_score(y_true, y_pred, average='weighted', zero_division=0)
        )

        # Macro metrics (equal weight to all classes)
        metrics['precision_macro'] = float(
            precision_score(y_true, y_pred, average='macro', zero_division=0)
        )
        metrics['recall_macro'] = float(
            recall_score(y_true, y_pred, average='macro', zero_division=0)
        )
        metrics['f1_macro'] = float(
            f1_score(y_true, y_pred, average='macro', zero_division=0)
        )

        # Cohen's Kappa (agreement measure)
        metrics['kappa'] = float(cohen_kappa_score(y_true, y_pred))

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)

        # Per-class metrics
        if self.compute_per_class:
            metrics['per_class'] = self._compute_per_class_metrics(y_true, y_pred)

        # Classification report
        if self.class_names is not None:
            target_names = self.class_names
        else:
            target_names = [f'Class_{i}' for i in np.unique(y_true)]

        metrics['classification_report'] = classification_report(
            y_true,
            y_pred,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )

        return metrics

    def _compute_per_class_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[int, Dict[str, float]]:
        """
        Compute metrics for each class individually.

        Args:
            y_true: True labels
            y_pred: Predicted labels

        Returns:
            Dictionary mapping class to metrics
        """
        unique_classes = np.unique(y_true)

        per_class = {}

        for cls in unique_classes:
            # Binary classification for this class vs rest
            y_true_binary = (y_true == cls).astype(int)
            y_pred_binary = (y_pred == cls).astype(int)

            per_class[int(cls)] = {
                'precision': float(precision_score(y_true_binary, y_pred_binary, zero_division=0)),
                'recall': float(recall_score(y_true_binary, y_pred_binary, zero_division=0)),
                'f1': float(f1_score(y_true_binary, y_pred_binary, zero_division=0)),
                'support': int(np.sum(y_true == cls))
            }

        return per_class

    def compute_topological_metrics(
        self,
        diagrams_true: List[Dict[int, np.ndarray]],
        diagrams_pred: List[Dict[int, np.ndarray]],
        labels: Optional[np.ndarray] = None
    ) -> Dict[str, any]:
        """
        Compute topological metrics.

        Args:
            diagrams_true: True persistence diagrams
            diagrams_pred: Predicted persistence diagrams
            labels: Class labels (for per-class analysis)

        Returns:
            Dictionary of topological metrics
        """
        metrics = {}

        # Overall bottleneck distance
        bottleneck_distances = []

        for diag_true, diag_pred in zip(diagrams_true, diagrams_pred):
            for dim in diag_true.keys():
                if dim in diag_pred:
                    distance = self.bottleneck_calculator.compute(
                        diag_true[dim],
                        diag_pred[dim]
                    )
                    bottleneck_distances.append(distance)

        if len(bottleneck_distances) > 0:
            bottleneck_distances = np.array(bottleneck_distances)

            metrics['bottleneck_mean'] = float(np.mean(bottleneck_distances))
            metrics['bottleneck_std'] = float(np.std(bottleneck_distances))
            metrics['bottleneck_max'] = float(np.max(bottleneck_distances))
            metrics['bottleneck_min'] = float(np.min(bottleneck_distances))

            # Topology preservation score (0-1, higher is better)
            metrics['topology_preservation'] = float(
                1.0 / (1.0 + np.mean(bottleneck_distances))
            )

        # Per-class topology metrics
        if labels is not None:
            metrics['per_class_topology'] = self._compute_per_class_topology(
                diagrams_true, diagrams_pred, labels
            )

        # Topological consistency within predicted diagrams
        metrics['topological_consistency'] = self._compute_topological_consistency(
            diagrams_pred, labels
        )

        return metrics

    def _compute_per_class_topology(
        self,
        diagrams_true: List[Dict[int, np.ndarray]],
        diagrams_pred: List[Dict[int, np.ndarray]],
        labels: np.ndarray
    ) -> Dict[int, Dict[str, float]]:
        """
        Compute topological metrics per class.

        Args:
            diagrams_true: True diagrams
            diagrams_pred: Predicted diagrams
            labels: Class labels

        Returns:
            Per-class topology metrics
        """
        unique_classes = np.unique(labels)

        per_class = {}

        for cls in unique_classes:
            class_indices = np.where(labels == cls)[0]

            class_distances = []

            for idx in class_indices:
                if idx < len(diagrams_true) and idx < len(diagrams_pred):
                    for dim in diagrams_true[idx].keys():
                        if dim in diagrams_pred[idx]:
                            distance = self.bottleneck_calculator.compute(
                                diagrams_true[idx][dim],
                                diagrams_pred[idx][dim]
                            )
                            class_distances.append(distance)

            if len(class_distances) > 0:
                class_distances = np.array(class_distances)

                per_class[int(cls)] = {
                    'mean_bottleneck': float(np.mean(class_distances)),
                    'std_bottleneck': float(np.std(class_distances)),
                    'preservation_score': float(1.0 / (1.0 + np.mean(class_distances)))
                }

        return per_class

    def _compute_topological_consistency(
        self,
        diagrams: List[Dict[int, np.ndarray]],
        labels: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute topological consistency within groups.

        High consistency means similar samples have similar topology.

        Args:
            diagrams: Persistence diagrams
            labels: Class labels (optional)

        Returns:
            Consistency metrics
        """
        if labels is None:
            # Overall consistency
            return self._compute_group_consistency(diagrams)

        # Per-class consistency
        unique_classes = np.unique(labels)

        class_consistencies = []

        for cls in unique_classes:
            class_indices = np.where(labels == cls)[0]
            class_diagrams = [diagrams[i] for i in class_indices]

            if len(class_diagrams) > 1:
                consistency = self._compute_group_consistency(class_diagrams)
                class_consistencies.append(consistency['mean_pairwise_distance'])

        if len(class_consistencies) > 0:
            return {
                'mean_class_consistency': float(np.mean(class_consistencies)),
                'std_class_consistency': float(np.std(class_consistencies))
            }
        else:
            return {'mean_class_consistency': 0.0, 'std_class_consistency': 0.0}

    def _compute_group_consistency(
        self,
        diagrams: List[Dict[int, np.ndarray]]
    ) -> Dict[str, float]:
        """
        Compute consistency within a group of diagrams.

        Args:
            diagrams: List of persistence diagrams

        Returns:
            Consistency metrics
        """
        if len(diagrams) < 2:
            return {'mean_pairwise_distance': 0.0}

        distances = []

        for i in range(len(diagrams)):
            for j in range(i + 1, len(diagrams)):
                for dim in diagrams[i].keys():
                    if dim in diagrams[j]:
                        distance = self.bottleneck_calculator.compute(
                            diagrams[i][dim],
                            diagrams[j][dim]
                        )
                        distances.append(distance)

        if len(distances) > 0:
            return {
                'mean_pairwise_distance': float(np.mean(distances)),
                'std_pairwise_distance': float(np.std(distances))
            }
        else:
            return {'mean_pairwise_distance': 0.0}

    def _compute_combined_score(
        self,
        classification_metrics: Dict,
        topology_metrics: Dict,
        class_weight: float = 0.7,
        topology_weight: float = 0.3
    ) -> float:
        """
        Compute combined score balancing classification and topology.

        Args:
            classification_metrics: Classification metrics
            topology_metrics: Topological metrics
            class_weight: Weight for classification score
            topology_weight: Weight for topology score

        Returns:
            Combined score (0-1, higher is better)
        """
        # Classification score (use F1 weighted)
        class_score = classification_metrics.get('f1_weighted', 0.0)

        # Topology score
        topo_score = topology_metrics.get('topology_preservation', 0.0)

        # Weighted combination
        combined = class_weight * class_score + topology_weight * topo_score

        return float(combined)

    def print_summary(self, metrics: Dict):
        """
        Print a formatted summary of evaluation metrics.

        Args:
            metrics: Dictionary of metrics from evaluate_all()
        """
        print("=" * 70)
        print("EVALUATION SUMMARY")
        print("=" * 70)

        # Classification metrics
        if 'classification' in metrics:
            print("\n📊 CLASSIFICATION METRICS")
            print("-" * 70)
            class_metrics = metrics['classification']

            print(f"  Overall Accuracy:      {class_metrics['accuracy']:.4f}")
            print(f"  Weighted F1 Score:     {class_metrics['f1_weighted']:.4f}")
            print(f"  Weighted Precision:    {class_metrics['precision_weighted']:.4f}")
            print(f"  Weighted Recall:       {class_metrics['recall_weighted']:.4f}")
            print(f"  Cohen's Kappa:         {class_metrics['kappa']:.4f}")

        # Topological metrics
        if 'topology' in metrics:
            print("\n🔷 TOPOLOGICAL METRICS")
            print("-" * 70)
            topo_metrics = metrics['topology']

            if 'bottleneck_mean' in topo_metrics:
                print(f"  Mean Bottleneck Dist:  {topo_metrics['bottleneck_mean']:.4f}")
                print(f"  Std Bottleneck Dist:   {topo_metrics['bottleneck_std']:.4f}")
                print(f"  Topology Preservation: {topo_metrics['topology_preservation']:.4f}")

            if 'topological_consistency' in topo_metrics:
                consistency = topo_metrics['topological_consistency']
                print(f"  Class Consistency:     {consistency.get('mean_class_consistency', 0):.4f}")

        # Combined score
        if 'combined_score' in metrics:
            print("\n⭐ COMBINED SCORE")
            print("-" * 70)
            print(f"  Overall Score:         {metrics['combined_score']:.4f}")

        print("\n" + "=" * 70)
