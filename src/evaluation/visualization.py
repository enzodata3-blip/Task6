"""
Visualization Module for Topological Features

This module provides comprehensive visualization tools for persistence diagrams,
bottleneck matchings, and topological features in hyperspectral image classification.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings

try:
    from persim import plot_diagrams, bottleneck_matching
    PERSIM_AVAILABLE = True
except ImportError:
    PERSIM_AVAILABLE = False


class TopologyVisualizer:
    """
    Visualize topological features and analysis results.
    """

    def __init__(
        self,
        figsize: Tuple[int, int] = (12, 8),
        color_scheme: str = 'viridis',
        save_dir: Optional[str] = None
    ):
        """
        Initialize visualizer.

        Args:
            figsize: Default figure size
            color_scheme: Color scheme for plots
            save_dir: Directory to save figures (if None, don't save)
        """
        self.figsize = figsize
        self.color_scheme = color_scheme
        self.save_dir = save_dir

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = figsize

    def plot_persistence_diagram(
        self,
        diagrams: Dict[int, np.ndarray],
        title: str = "Persistence Diagram",
        save_name: Optional[str] = None
    ):
        """
        Plot persistence diagram with different colors for each dimension.

        Args:
            diagrams: Dictionary mapping dimension to persistence diagram
            title: Plot title
            save_name: Filename to save (if None, display only)
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = {
            0: '#1f77b4',  # Blue for H0 (connected components)
            1: '#ff7f0e',  # Orange for H1 (loops)
            2: '#2ca02c'   # Green for H2 (voids)
        }

        labels = {
            0: 'H₀ (Components)',
            1: 'H₁ (Loops)',
            2: 'H₂ (Voids)'
        }

        # Find max value for diagonal
        max_val = 0
        for dim, diagram in diagrams.items():
            if len(diagram) > 0:
                max_val = max(max_val, np.max(diagram))

        # Plot diagonal
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1, label='Diagonal')

        # Plot each dimension
        for dim, diagram in diagrams.items():
            if len(diagram) > 0:
                # Compute persistence (lifespan)
                persistence = diagram[:, 1] - diagram[:, 0]

                # Plot with size proportional to persistence
                sizes = 50 + 200 * (persistence / np.max(persistence))

                ax.scatter(
                    diagram[:, 0],
                    diagram[:, 1],
                    c=colors.get(dim, 'gray'),
                    s=sizes,
                    alpha=0.6,
                    label=labels.get(dim, f'H{dim}'),
                    edgecolors='black',
                    linewidths=0.5
                )

        ax.set_xlabel('Birth', fontsize=12)
        ax.set_ylabel('Death', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_persistence_barcode(
        self,
        diagrams: Dict[int, np.ndarray],
        title: str = "Persistence Barcode",
        save_name: Optional[str] = None
    ):
        """
        Plot persistence barcode.

        Args:
            diagrams: Persistence diagrams
            title: Plot title
            save_name: Filename to save
        """
        fig, axes = plt.subplots(len(diagrams), 1, figsize=(self.figsize[0], 3 * len(diagrams)))

        if len(diagrams) == 1:
            axes = [axes]

        colors = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'}
        labels = {0: 'H₀ (Components)', 1: 'H₁ (Loops)', 2: 'H₂ (Voids)'}

        for idx, (dim, diagram) in enumerate(sorted(diagrams.items())):
            ax = axes[idx]

            if len(diagram) > 0:
                # Sort by birth time
                sorted_indices = np.argsort(diagram[:, 0])
                diagram_sorted = diagram[sorted_indices]

                # Plot bars
                for i, (birth, death) in enumerate(diagram_sorted):
                    ax.plot([birth, death], [i, i],
                           color=colors.get(dim, 'gray'),
                           linewidth=2,
                           alpha=0.7)

                ax.set_ylabel('Feature Index', fontsize=10)
                ax.set_title(labels.get(dim, f'H{dim}'), fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='x')

            else:
                ax.text(0.5, 0.5, 'No features',
                       ha='center', va='center',
                       transform=ax.transAxes,
                       fontsize=12, color='gray')
                ax.set_title(labels.get(dim, f'H{dim}'), fontsize=11, fontweight='bold')

        axes[-1].set_xlabel('Filtration Value', fontsize=11)
        fig.suptitle(title, fontsize=14, fontweight='bold', y=1.0)

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_bottleneck_matching(
        self,
        diagram1: np.ndarray,
        diagram2: np.ndarray,
        title: str = "Bottleneck Matching",
        save_name: Optional[str] = None
    ):
        """
        Plot bottleneck distance matching between two diagrams.

        Args:
            diagram1: First persistence diagram
            diagram2: Second persistence diagram
            title: Plot title
            save_name: Filename to save
        """
        if not PERSIM_AVAILABLE:
            warnings.warn("persim not available for bottleneck matching visualization")
            return

        fig, ax = plt.subplots(figsize=self.figsize)

        # Compute matching
        from persim import bottleneck
        distance, matching = bottleneck(diagram1, diagram2, matching=True)

        # Plot diagrams
        max_val = max(np.max(diagram1) if len(diagram1) > 0 else 0,
                     np.max(diagram2) if len(diagram2) > 0 else 0)

        # Diagonal
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

        # Plot diagram 1
        if len(diagram1) > 0:
            ax.scatter(diagram1[:, 0], diagram1[:, 1],
                      c='blue', s=100, alpha=0.6, label='Diagram 1',
                      edgecolors='black', linewidths=0.5)

        # Plot diagram 2
        if len(diagram2) > 0:
            ax.scatter(diagram2[:, 0], diagram2[:, 1],
                      c='red', s=100, alpha=0.6, label='Diagram 2',
                      edgecolors='black', linewidths=0.5)

        # Plot matching lines
        if matching is not None:
            for match in matching:
                if match[0] < len(diagram1) and match[1] < len(diagram2):
                    p1 = diagram1[match[0]]
                    p2 = diagram2[match[1]]
                    ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                           'gray', alpha=0.3, linewidth=1)

        ax.set_xlabel('Birth', fontsize=12)
        ax.set_ylabel('Death', fontsize=12)
        ax.set_title(f"{title}\nBottleneck Distance: {distance:.4f}",
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_betti_curves(
        self,
        betti_curves: Dict[int, np.ndarray],
        filtration_values: np.ndarray,
        title: str = "Betti Curves",
        save_name: Optional[str] = None
    ):
        """
        Plot Betti curves showing number of features vs filtration parameter.

        Args:
            betti_curves: Dictionary mapping dimension to Betti curve
            filtration_values: Filtration parameter values
            title: Plot title
            save_name: Filename to save
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = {0: '#1f77b4', 1: '#ff7f0e', 2: '#2ca02c'}
        labels = {0: 'β₀ (Components)', 1: 'β₁ (Loops)', 2: 'β₂ (Voids)'}

        for dim, curve in betti_curves.items():
            ax.plot(filtration_values, curve,
                   color=colors.get(dim, 'gray'),
                   linewidth=2,
                   label=labels.get(dim, f'β{dim}'),
                   alpha=0.8)

        ax.set_xlabel('Filtration Parameter', fontsize=12)
        ax.set_ylabel('Betti Number', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best', fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_training_topology_evolution(
        self,
        epoch_diagrams: List[Dict[int, np.ndarray]],
        epochs: List[int],
        dimension: int = 1,
        title: Optional[str] = None,
        save_name: Optional[str] = None
    ):
        """
        Visualize how topology evolves during training.

        Args:
            epoch_diagrams: List of persistence diagrams per epoch
            epochs: Epoch numbers
            dimension: Which homology dimension to visualize
            title: Plot title
            save_name: Filename to save
        """
        if title is None:
            title = f"Topology Evolution During Training (H{dimension})"

        fig, ax = plt.subplots(figsize=(self.figsize[0], self.figsize[1]))

        # Color map for epochs
        cmap = plt.cm.get_cmap(self.color_scheme)
        colors = [cmap(i / len(epochs)) for i in range(len(epochs))]

        # Find max value for diagonal
        max_val = 0
        for diagrams in epoch_diagrams:
            if dimension in diagrams and len(diagrams[dimension]) > 0:
                max_val = max(max_val, np.max(diagrams[dimension]))

        # Plot diagonal
        ax.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1)

        # Plot each epoch with different opacity
        for idx, (epoch, diagrams) in enumerate(zip(epochs, epoch_diagrams)):
            if dimension in diagrams and len(diagrams[dimension]) > 0:
                diagram = diagrams[dimension]

                alpha = 0.3 + 0.7 * (idx / len(epochs))  # Fade in over time

                ax.scatter(
                    diagram[:, 0],
                    diagram[:, 1],
                    c=[colors[idx]],
                    s=50,
                    alpha=alpha,
                    label=f'Epoch {epoch}' if idx % max(1, len(epochs)//5) == 0 else '',
                    edgecolors='black',
                    linewidths=0.3
                )

        ax.set_xlabel('Birth', fontsize=12)
        ax.set_ylabel('Death', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=8, ncol=2)
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal')

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_confusion_matrix(
        self,
        confusion_mat: np.ndarray,
        class_names: Optional[List[str]] = None,
        title: str = "Confusion Matrix",
        save_name: Optional[str] = None
    ):
        """
        Plot confusion matrix.

        Args:
            confusion_mat: Confusion matrix
            class_names: Class names
            title: Plot title
            save_name: Filename to save
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        # Normalize to percentages
        confusion_pct = confusion_mat.astype('float') / confusion_mat.sum(axis=1)[:, np.newaxis] * 100

        sns.heatmap(
            confusion_pct,
            annot=True,
            fmt='.1f',
            cmap='Blues',
            xticklabels=class_names if class_names else range(len(confusion_mat)),
            yticklabels=class_names if class_names else range(len(confusion_mat)),
            cbar_kws={'label': 'Percentage (%)'},
            ax=ax
        )

        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_topology_preservation_scores(
        self,
        class_names: List[str],
        preservation_scores: List[float],
        title: str = "Topology Preservation by Class",
        save_name: Optional[str] = None
    ):
        """
        Plot topology preservation scores for each class.

        Args:
            class_names: Class names
            preservation_scores: Preservation scores per class
            title: Plot title
            save_name: Filename to save
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        colors = plt.cm.RdYlGn(np.array(preservation_scores))

        bars = ax.barh(class_names, preservation_scores, color=colors, alpha=0.8, edgecolor='black')

        ax.set_xlabel('Topology Preservation Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlim(0, 1.0)
        ax.grid(True, alpha=0.3, axis='x')

        # Add value labels
        for i, (bar, score) in enumerate(zip(bars, preservation_scores)):
            ax.text(score + 0.02, i, f'{score:.3f}',
                   va='center', fontsize=9)

        plt.tight_layout()

        if save_name and self.save_dir:
            plt.savefig(f"{self.save_dir}/{save_name}", dpi=300, bbox_inches='tight')

        plt.show()

    def plot_comprehensive_report(
        self,
        metrics: Dict,
        diagrams_sample: Optional[Dict[int, np.ndarray]] = None,
        save_prefix: Optional[str] = None
    ):
        """
        Create a comprehensive visualization report.

        Args:
            metrics: Metrics dictionary from evaluate_all()
            diagrams_sample: Sample persistence diagram to visualize
            save_prefix: Prefix for saved files
        """
        # 1. Classification metrics
        if 'classification' in metrics:
            class_metrics = metrics['classification']

            # Confusion matrix
            if 'confusion_matrix' in class_metrics:
                self.plot_confusion_matrix(
                    class_metrics['confusion_matrix'],
                    title="Confusion Matrix",
                    save_name=f"{save_prefix}_confusion.png" if save_prefix else None
                )

        # 2. Sample persistence diagram
        if diagrams_sample is not None:
            self.plot_persistence_diagram(
                diagrams_sample,
                title="Sample Persistence Diagram",
                save_name=f"{save_prefix}_persistence.png" if save_prefix else None
            )

        # 3. Topology preservation by class
        if 'topology' in metrics and 'per_class_topology' in metrics['topology']:
            per_class_topo = metrics['topology']['per_class_topology']

            class_names = [f"Class {cls}" for cls in per_class_topo.keys()]
            preservation_scores = [
                per_class_topo[cls]['preservation_score']
                for cls in per_class_topo.keys()
            ]

            self.plot_topology_preservation_scores(
                class_names,
                preservation_scores,
                save_name=f"{save_prefix}_preservation.png" if save_prefix else None
            )
