"""
Topological Feature Extraction for Hyperspectral Images

This module extracts topological features from hyperspectral image data
using persistent homology and converts them into feature representations
suitable for machine learning models.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import warnings

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from topology.persistent_homology import PersistentHomologyComputer, compute_persistence_statistics

try:
    from giotto_tda.diagrams import PersistenceImage, PersistenceLandscape, Silhouette, BettiCurve
    GIOTTO_AVAILABLE = True
except ImportError:
    GIOTTO_AVAILABLE = False
    warnings.warn("giotto-tda not available. Some features will be limited.")


class TopologyExtractor:
    """
    Extract topological features from hyperspectral image patches.

    This class handles:
    1. Point cloud construction from HSI data
    2. Persistent homology computation
    3. Feature vectorization for ML models
    """

    def __init__(
        self,
        construction_method: str = 'spectral_spatial_hybrid',
        patch_size: int = 7,
        max_dimension: int = 2,
        filtration_type: str = 'rips',
        dimension_reduction: Optional[Dict] = None,
        feature_types: Optional[List[str]] = None
    ):
        """
        Initialize topology extractor.

        Args:
            construction_method: How to build point clouds from HSI data
                - 'pixel_spectra': Each pixel's spectrum as a point
                - 'spatial_patches': Spatial patches as points
                - 'spectral_spatial_hybrid': Combined approach
                - 'grassmann': Project to Grassmann manifold
            patch_size: Size of spatial neighborhood
            max_dimension: Maximum homology dimension
            filtration_type: Type of filtration ('rips', 'alpha', 'cubical')
            dimension_reduction: Dict with 'method' and 'n_components' for dimensionality reduction
            feature_types: List of feature representations to use
        """
        self.construction_method = construction_method
        self.patch_size = patch_size
        self.max_dimension = max_dimension
        self.filtration_type = filtration_type

        # Dimension reduction setup
        self.dimension_reduction = dimension_reduction
        if dimension_reduction and dimension_reduction.get('enabled', False):
            method = dimension_reduction.get('method', 'pca')
            n_components = dimension_reduction.get('n_components', 50)

            if method == 'pca':
                self.reducer = PCA(n_components=n_components)
            else:
                raise ValueError(f"Unsupported dimension reduction method: {method}")

            self.scaler = StandardScaler()
        else:
            self.reducer = None
            self.scaler = None

        # Persistent homology computer
        self.ph_computer = PersistentHomologyComputer(
            max_dimension=max_dimension,
            filtration_type=filtration_type
        )

        # Feature types to extract
        if feature_types is None:
            self.feature_types = ['statistics', 'persistence_image']
        else:
            self.feature_types = feature_types

        # Feature vectorizers
        self._init_feature_vectorizers()

    def _init_feature_vectorizers(self):
        """Initialize feature vectorization tools."""
        self.vectorizers = {}

        if GIOTTO_AVAILABLE:
            if 'persistence_image' in self.feature_types:
                self.vectorizers['persistence_image'] = PersistenceImage(
                    sigma=0.1,
                    n_bins=20
                )

            if 'persistence_landscape' in self.feature_types:
                self.vectorizers['persistence_landscape'] = PersistenceLandscape(
                    n_layers=5,
                    n_bins=100
                )

            if 'silhouette' in self.feature_types:
                self.vectorizers['silhouette'] = Silhouette(
                    n_bins=100
                )

            if 'betti_curve' in self.feature_types:
                self.vectorizers['betti_curve'] = BettiCurve(
                    n_bins=100
                )

    def extract_features(
        self,
        hsi_patch: np.ndarray,
        return_diagrams: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, Dict[int, np.ndarray]]]:
        """
        Extract topological features from a hyperspectral image patch.

        Args:
            hsi_patch: HSI patch, shape (height, width, n_bands) or (n_pixels, n_bands)
            return_diagrams: If True, also return persistence diagrams

        Returns:
            Feature vector, or (feature_vector, diagrams) if return_diagrams=True
        """
        # Construct point cloud
        point_cloud = self._construct_point_cloud(hsi_patch)

        # Apply dimension reduction if configured
        if self.reducer is not None:
            point_cloud = self._apply_dimension_reduction(point_cloud)

        # Compute persistence diagrams
        diagrams = self.ph_computer.compute_persistence_diagram(point_cloud)

        # Vectorize features
        features = self._vectorize_features(diagrams)

        if return_diagrams:
            return features, diagrams
        else:
            return features

    def extract_batch_features(
        self,
        hsi_patches: List[np.ndarray],
        return_diagrams: bool = False,
        n_jobs: int = 1
    ) -> Union[np.ndarray, Tuple[np.ndarray, List[Dict[int, np.ndarray]]]]:
        """
        Extract topological features from multiple HSI patches.

        Args:
            hsi_patches: List of HSI patches
            return_diagrams: If True, also return persistence diagrams
            n_jobs: Number of parallel jobs

        Returns:
            Feature matrix, or (feature_matrix, diagrams_list) if return_diagrams=True
        """
        if n_jobs == 1:
            # Sequential processing
            results = [self.extract_features(patch, return_diagrams=True) for patch in hsi_patches]
        else:
            # Parallel processing
            from joblib import Parallel, delayed
            results = Parallel(n_jobs=n_jobs)(
                delayed(self.extract_features)(patch, return_diagrams=True)
                for patch in hsi_patches
            )

        # Separate features and diagrams
        features_list = [r[0] for r in results]
        diagrams_list = [r[1] for r in results]

        # Stack features into matrix
        feature_matrix = np.vstack(features_list)

        if return_diagrams:
            return feature_matrix, diagrams_list
        else:
            return feature_matrix

    def _construct_point_cloud(self, hsi_patch: np.ndarray) -> np.ndarray:
        """
        Construct point cloud from HSI patch.

        Args:
            hsi_patch: HSI patch data

        Returns:
            Point cloud array
        """
        if self.construction_method == 'pixel_spectra':
            return self._pixel_spectra_point_cloud(hsi_patch)

        elif self.construction_method == 'spatial_patches':
            return self._spatial_patches_point_cloud(hsi_patch)

        elif self.construction_method == 'spectral_spatial_hybrid':
            return self._hybrid_point_cloud(hsi_patch)

        elif self.construction_method == 'grassmann':
            return self._grassmann_point_cloud(hsi_patch)

        else:
            raise ValueError(f"Unknown construction method: {self.construction_method}")

    def _pixel_spectra_point_cloud(self, hsi_patch: np.ndarray) -> np.ndarray:
        """
        Treat each pixel's spectrum as a point in high-dimensional space.

        Args:
            hsi_patch: HSI patch, shape (height, width, n_bands)

        Returns:
            Point cloud, shape (n_pixels, n_bands)
        """
        if hsi_patch.ndim == 3:
            # Reshape to (n_pixels, n_bands)
            height, width, n_bands = hsi_patch.shape
            point_cloud = hsi_patch.reshape(-1, n_bands)
        else:
            # Already in correct format
            point_cloud = hsi_patch

        return point_cloud

    def _spatial_patches_point_cloud(self, hsi_patch: np.ndarray) -> np.ndarray:
        """
        Extract spatial patches and treat them as points.

        Args:
            hsi_patch: HSI patch, shape (height, width, n_bands)

        Returns:
            Point cloud of spatial features
        """
        if hsi_patch.ndim != 3:
            raise ValueError("Spatial patches method requires 3D input")

        height, width, n_bands = hsi_patch.shape

        # Extract overlapping patches
        patches = []
        half_size = self.patch_size // 2

        for i in range(half_size, height - half_size):
            for j in range(half_size, width - half_size):
                patch = hsi_patch[
                    i - half_size:i + half_size + 1,
                    j - half_size:j + half_size + 1,
                    :
                ]
                # Flatten spatial dimensions but keep spectral
                patch_vector = patch.reshape(-1, n_bands).mean(axis=0)
                patches.append(patch_vector)

        return np.array(patches)

    def _hybrid_point_cloud(self, hsi_patch: np.ndarray) -> np.ndarray:
        """
        Combine spectral and spatial information.

        Each point includes both spectral values and spatial coordinates.

        Args:
            hsi_patch: HSI patch, shape (height, width, n_bands)

        Returns:
            Point cloud with spectral + spatial features
        """
        if hsi_patch.ndim != 3:
            raise ValueError("Hybrid method requires 3D input")

        height, width, n_bands = hsi_patch.shape

        # Create point cloud with spatial coordinates
        points = []

        for i in range(height):
            for j in range(width):
                # Spectral values
                spectrum = hsi_patch[i, j, :]

                # Normalized spatial coordinates
                spatial = np.array([i / height, j / width])

                # Combine (optionally weight spatial vs spectral)
                # Here we scale spatial coordinates to be comparable to spectral
                point = np.concatenate([spectrum, spatial * np.std(spectrum)])

                points.append(point)

        return np.array(points)

    def _grassmann_point_cloud(self, hsi_patch: np.ndarray) -> np.ndarray:
        """
        Project HSI data to Grassmann manifold.

        This approach is particularly effective for hyperspectral movies/sequences.
        Based on "Persistent Homology on Grassmann Manifolds for Analysis of
        Hyperspectral Movies" (Chepushtanova et al.)

        Args:
            hsi_patch: HSI patch, shape (height, width, n_bands)

        Returns:
            Point cloud on Grassmann manifold
        """
        if hsi_patch.ndim != 3:
            raise ValueError("Grassmann method requires 3D input")

        # Use SVD to project to Grassmann manifold
        height, width, n_bands = hsi_patch.shape
        data_matrix = hsi_patch.reshape(-1, n_bands)

        # Compute subspace via SVD
        U, s, Vt = np.linalg.svd(data_matrix, full_matrices=False)

        # Use top k singular vectors as point on Grassmann manifold
        k = min(10, min(data_matrix.shape))
        point_cloud = U[:, :k]

        return point_cloud

    def _apply_dimension_reduction(self, point_cloud: np.ndarray) -> np.ndarray:
        """
        Apply dimensionality reduction to point cloud.

        Args:
            point_cloud: High-dimensional point cloud

        Returns:
            Reduced point cloud
        """
        # Normalize
        point_cloud_scaled = self.scaler.fit_transform(point_cloud)

        # Reduce dimensions
        point_cloud_reduced = self.reducer.fit_transform(point_cloud_scaled)

        return point_cloud_reduced

    def _vectorize_features(self, diagrams: Dict[int, np.ndarray]) -> np.ndarray:
        """
        Convert persistence diagrams to feature vectors.

        Args:
            diagrams: Persistence diagrams by dimension

        Returns:
            Feature vector
        """
        features = []

        # Always include persistence statistics
        if 'statistics' in self.feature_types:
            stats = compute_persistence_statistics(diagrams)
            features.append(np.array(list(stats.values())))

        # Add other feature representations if available
        if GIOTTO_AVAILABLE:
            for feature_type, vectorizer in self.vectorizers.items():
                if feature_type in self.feature_types:
                    try:
                        # Convert diagrams to format expected by giotto-tda
                        # giotto expects list of diagrams in shape (n_features, 3)
                        # where columns are [birth, death, dimension]
                        giotto_diagrams = self._convert_to_giotto_format(diagrams)

                        # Transform
                        vectorized = vectorizer.fit_transform([giotto_diagrams])[0]

                        features.append(vectorized.flatten())
                    except Exception as e:
                        warnings.warn(f"Failed to compute {feature_type}: {e}")

        # Concatenate all features
        if len(features) > 0:
            return np.concatenate(features)
        else:
            return np.array([])

    def _convert_to_giotto_format(
        self,
        diagrams: Dict[int, np.ndarray]
    ) -> np.ndarray:
        """
        Convert diagrams to giotto-tda format.

        Args:
            diagrams: Dictionary of diagrams by dimension

        Returns:
            Array of shape (n_points, 3) with columns [birth, death, dimension]
        """
        points = []

        for dim, diagram in diagrams.items():
            if len(diagram) > 0:
                # Add dimension column
                dim_column = np.full((len(diagram), 1), dim)
                points.append(np.hstack([diagram, dim_column]))

        if len(points) > 0:
            return np.vstack(points)
        else:
            return np.array([]).reshape(0, 3)

    def get_feature_dimension(self) -> int:
        """
        Get the dimension of the feature vector.

        Returns:
            Feature dimension
        """
        # Create a dummy example to determine feature dimension
        dummy_patch = np.random.randn(self.patch_size, self.patch_size, 10)
        dummy_features = self.extract_features(dummy_patch)

        return len(dummy_features)


def create_topology_extractor(config: Dict) -> TopologyExtractor:
    """
    Factory function to create TopologyExtractor from config.

    Args:
        config: Configuration dictionary

    Returns:
        Configured TopologyExtractor
    """
    filtration_config = config.get('filtration', {})
    ph_config = config.get('persistent_homology', {})
    feature_config = config.get('feature_engineering', {})

    # Determine which feature types to use
    feature_types = ['statistics']

    if feature_config.get('use_persistence_images', False):
        feature_types.append('persistence_image')

    if feature_config.get('use_persistence_landscapes', False):
        feature_types.append('persistence_landscape')

    if feature_config.get('use_silhouettes', False):
        feature_types.append('silhouette')

    if feature_config.get('use_betti_curves', False):
        feature_types.append('betti_curve')

    return TopologyExtractor(
        construction_method=filtration_config.get('construction_method', 'spectral_spatial_hybrid'),
        patch_size=filtration_config.get('patch_size', 7),
        max_dimension=ph_config.get('max_dimension', 2),
        filtration_type=ph_config.get('filtration_type', 'rips'),
        dimension_reduction=filtration_config.get('dimension_reduction'),
        feature_types=feature_types
    )
