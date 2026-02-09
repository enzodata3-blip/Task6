"""
Persistent Homology Computation Module

This module computes persistent homology for hyperspectral image data,
extracting topological features that capture multi-scale geometric structures.

Persistent homology tracks the birth and death of topological features
(connected components, loops, voids) as we vary a scale parameter.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional, Union
import warnings

try:
    import gudhi
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False
    warnings.warn("GUDHI not available. Install with: pip install gudhi")

try:
    from ripser import ripser
    RIPSER_AVAILABLE = True
except ImportError:
    RIPSER_AVAILABLE = False
    warnings.warn("ripser not available. Install with: pip install ripser")


class PersistentHomologyComputer:
    """
    Compute persistent homology from point cloud data.

    This class provides methods to construct filtrations and compute
    persistence diagrams from hyperspectral image patches.
    """

    def __init__(
        self,
        max_dimension: int = 2,
        filtration_type: str = 'rips',
        max_edge_length: float = 2.0,
        min_persistence: float = 0.01
    ):
        """
        Initialize persistent homology computer.

        Args:
            max_dimension: Maximum homology dimension to compute (0, 1, 2)
            filtration_type: Type of filtration ('rips', 'alpha', 'cubical')
            max_edge_length: Maximum edge length for Rips complex
            min_persistence: Minimum persistence threshold (noise filtering)
        """
        self.max_dimension = max_dimension
        self.filtration_type = filtration_type
        self.max_edge_length = max_edge_length
        self.min_persistence = min_persistence

        # Check availability
        if filtration_type in ['rips', 'alpha'] and not (GUDHI_AVAILABLE or RIPSER_AVAILABLE):
            raise ImportError("Either GUDHI or ripser is required for Rips/Alpha complexes")

    def compute_persistence_diagram(
        self,
        point_cloud: np.ndarray,
        **kwargs
    ) -> Dict[int, np.ndarray]:
        """
        Compute persistence diagram from point cloud.

        Args:
            point_cloud: Input point cloud, shape (n_points, n_dimensions)
            **kwargs: Additional parameters for filtration construction

        Returns:
            Dictionary mapping homology dimension to persistence diagram
            Each diagram is an array of [birth, death] pairs
        """
        if self.filtration_type == 'rips':
            return self._compute_rips_persistence(point_cloud, **kwargs)
        elif self.filtration_type == 'alpha':
            return self._compute_alpha_persistence(point_cloud, **kwargs)
        elif self.filtration_type == 'cubical':
            return self._compute_cubical_persistence(point_cloud, **kwargs)
        else:
            raise ValueError(f"Unknown filtration type: {self.filtration_type}")

    def _compute_rips_persistence(
        self,
        point_cloud: np.ndarray,
        metric: str = 'euclidean'
    ) -> Dict[int, np.ndarray]:
        """
        Compute persistence using Vietoris-Rips complex.

        The Rips complex connects points within a given distance threshold.
        It's efficient for general point clouds.

        Args:
            point_cloud: Input point cloud
            metric: Distance metric ('euclidean', 'manhattan', etc.)

        Returns:
            Persistence diagrams by dimension
        """
        # Use ripser if available (faster for Rips)
        if RIPSER_AVAILABLE:
            result = ripser(
                point_cloud,
                maxdim=self.max_dimension,
                thresh=self.max_edge_length,
                metric=metric
            )
            diagrams = result['dgms']

            # Convert to dictionary format
            persistence_dict = {}
            for dim in range(min(len(diagrams), self.max_dimension + 1)):
                diagram = diagrams[dim]
                # Filter by minimum persistence
                persistence = diagram[:, 1] - diagram[:, 0]
                mask = persistence >= self.min_persistence
                persistence_dict[dim] = diagram[mask]

            return persistence_dict

        # Fall back to GUDHI
        elif GUDHI_AVAILABLE:
            rips_complex = gudhi.RipsComplex(
                points=point_cloud,
                max_edge_length=self.max_edge_length
            )
            simplex_tree = rips_complex.create_simplex_tree(
                max_dimension=self.max_dimension + 1
            )
            simplex_tree.persistence()

            return self._extract_diagrams_from_simplex_tree(simplex_tree)

        else:
            raise ImportError("Neither ripser nor GUDHI is available")

    def _compute_alpha_persistence(
        self,
        point_cloud: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """
        Compute persistence using Alpha complex.

        Alpha complex is based on Delaunay triangulation and captures
        geometric features more accurately than Rips for low-dimensional data.

        Args:
            point_cloud: Input point cloud

        Returns:
            Persistence diagrams by dimension
        """
        if not GUDHI_AVAILABLE:
            raise ImportError("GUDHI is required for Alpha complex")

        alpha_complex = gudhi.AlphaComplex(points=point_cloud)
        simplex_tree = alpha_complex.create_simplex_tree()
        simplex_tree.persistence()

        return self._extract_diagrams_from_simplex_tree(simplex_tree)

    def _compute_cubical_persistence(
        self,
        image: np.ndarray
    ) -> Dict[int, np.ndarray]:
        """
        Compute persistence using Cubical complex.

        Cubical complex is efficient for image data, treating pixels as cubes.

        Args:
            image: Input image (2D or 3D array)

        Returns:
            Persistence diagrams by dimension
        """
        if not GUDHI_AVAILABLE:
            raise ImportError("GUDHI is required for Cubical complex")

        # Flatten to 1D if needed for GUDHI
        if image.ndim > 1:
            shape = image.shape
            image_flat = image.flatten()
        else:
            image_flat = image
            shape = (len(image),)

        cubical_complex = gudhi.CubicalComplex(
            dimensions=shape,
            top_dimensional_cells=image_flat
        )
        cubical_complex.persistence()

        return self._extract_diagrams_from_cubical_complex(cubical_complex)

    def _extract_diagrams_from_simplex_tree(
        self,
        simplex_tree
    ) -> Dict[int, np.ndarray]:
        """
        Extract persistence diagrams from GUDHI simplex tree.

        Args:
            simplex_tree: GUDHI SimplexTree object with computed persistence

        Returns:
            Dictionary of persistence diagrams
        """
        persistence = simplex_tree.persistence()

        diagrams_dict = {}
        for dim in range(self.max_dimension + 1):
            pairs = simplex_tree.persistence_intervals_in_dimension(dim)

            # Filter infinite values and minimum persistence
            finite_pairs = []
            for birth, death in pairs:
                if np.isfinite(death) and (death - birth) >= self.min_persistence:
                    finite_pairs.append([birth, death])

            diagrams_dict[dim] = np.array(finite_pairs) if finite_pairs else np.array([]).reshape(0, 2)

        return diagrams_dict

    def _extract_diagrams_from_cubical_complex(
        self,
        cubical_complex
    ) -> Dict[int, np.ndarray]:
        """
        Extract persistence diagrams from GUDHI cubical complex.

        Args:
            cubical_complex: GUDHI CubicalComplex object

        Returns:
            Dictionary of persistence diagrams
        """
        persistence = cubical_complex.persistence()

        diagrams_dict = {}
        for dim in range(self.max_dimension + 1):
            pairs = cubical_complex.persistence_intervals_in_dimension(dim)

            # Filter
            finite_pairs = []
            for birth, death in pairs:
                if np.isfinite(death) and (death - birth) >= self.min_persistence:
                    finite_pairs.append([birth, death])

            diagrams_dict[dim] = np.array(finite_pairs) if finite_pairs else np.array([]).reshape(0, 2)

        return diagrams_dict

    def compute_batch_persistence(
        self,
        point_clouds: List[np.ndarray],
        n_jobs: int = 1
    ) -> List[Dict[int, np.ndarray]]:
        """
        Compute persistence diagrams for multiple point clouds.

        Args:
            point_clouds: List of point clouds
            n_jobs: Number of parallel jobs (-1 for all cores)

        Returns:
            List of persistence diagram dictionaries
        """
        if n_jobs == 1:
            # Sequential processing
            return [self.compute_persistence_diagram(pc) for pc in point_clouds]

        # Parallel processing
        from joblib import Parallel, delayed

        diagrams = Parallel(n_jobs=n_jobs)(
            delayed(self.compute_persistence_diagram)(pc)
            for pc in point_clouds
        )

        return diagrams

    def compute_betti_numbers(
        self,
        point_cloud: np.ndarray,
        filtration_values: Optional[np.ndarray] = None
    ) -> Dict[int, np.ndarray]:
        """
        Compute Betti numbers as a function of filtration parameter.

        Betti numbers count the number of k-dimensional holes at each scale.
        β_0 = number of connected components
        β_1 = number of loops/cycles
        β_2 = number of voids

        Args:
            point_cloud: Input point cloud
            filtration_values: Filtration values to evaluate (if None, use automatic)

        Returns:
            Dictionary mapping dimension to Betti curve (array of Betti numbers)
        """
        diagrams = self.compute_persistence_diagram(point_cloud)

        if filtration_values is None:
            # Automatically determine filtration range
            all_values = []
            for dim_diagrams in diagrams.values():
                if len(dim_diagrams) > 0:
                    all_values.extend(dim_diagrams.flatten())

            if not all_values:
                filtration_values = np.linspace(0, 1, 100)
            else:
                min_val, max_val = np.min(all_values), np.max(all_values)
                filtration_values = np.linspace(min_val, max_val, 100)

        betti_curves = {}

        for dim, diagram in diagrams.items():
            betti_curve = np.zeros(len(filtration_values))

            for i, t in enumerate(filtration_values):
                # Count features alive at time t
                if len(diagram) > 0:
                    alive = np.sum((diagram[:, 0] <= t) & (diagram[:, 1] > t))
                    betti_curve[i] = alive

            betti_curves[dim] = betti_curve

        return betti_curves

    def get_most_persistent_features(
        self,
        diagrams: Dict[int, np.ndarray],
        n_features: int = 10
    ) -> Dict[int, np.ndarray]:
        """
        Extract the most persistent features from each dimension.

        Persistence (lifespan) = death - birth
        More persistent features are more significant and less likely to be noise.

        Args:
            diagrams: Persistence diagrams by dimension
            n_features: Number of top features to keep per dimension

        Returns:
            Filtered diagrams with only most persistent features
        """
        filtered_diagrams = {}

        for dim, diagram in diagrams.items():
            if len(diagram) == 0:
                filtered_diagrams[dim] = diagram
                continue

            # Compute persistence (lifespan)
            persistence = diagram[:, 1] - diagram[:, 0]

            # Get indices of top n features
            top_indices = np.argsort(persistence)[-n_features:]

            filtered_diagrams[dim] = diagram[top_indices]

        return filtered_diagrams


def compute_persistence_statistics(
    diagrams: Dict[int, np.ndarray]
) -> Dict[str, float]:
    """
    Compute statistical summaries of persistence diagrams.

    These statistics can be used as features for machine learning.

    Args:
        diagrams: Persistence diagrams by dimension

    Returns:
        Dictionary of statistical features
    """
    stats = {}

    for dim, diagram in diagrams.items():
        if len(diagram) == 0:
            stats[f'dim{dim}_n_features'] = 0
            stats[f'dim{dim}_mean_lifetime'] = 0.0
            stats[f'dim{dim}_std_lifetime'] = 0.0
            stats[f'dim{dim}_max_lifetime'] = 0.0
            stats[f'dim{dim}_sum_lifetime'] = 0.0
            stats[f'dim{dim}_entropy'] = 0.0
            continue

        # Compute lifetimes (persistence)
        lifetimes = diagram[:, 1] - diagram[:, 0]

        # Basic statistics
        stats[f'dim{dim}_n_features'] = len(diagram)
        stats[f'dim{dim}_mean_lifetime'] = float(np.mean(lifetimes))
        stats[f'dim{dim}_std_lifetime'] = float(np.std(lifetimes))
        stats[f'dim{dim}_max_lifetime'] = float(np.max(lifetimes))
        stats[f'dim{dim}_sum_lifetime'] = float(np.sum(lifetimes))

        # Birth and death statistics
        stats[f'dim{dim}_mean_birth'] = float(np.mean(diagram[:, 0]))
        stats[f'dim{dim}_mean_death'] = float(np.mean(diagram[:, 1]))

        # Persistence entropy
        if np.sum(lifetimes) > 0:
            probabilities = lifetimes / np.sum(lifetimes)
            entropy = -np.sum(probabilities * np.log(probabilities + 1e-10))
            stats[f'dim{dim}_entropy'] = float(entropy)
        else:
            stats[f'dim{dim}_entropy'] = 0.0

    return stats
