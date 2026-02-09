# Topological Data Analysis for Hyperspectral Image Classification

## Project Overview

This project enhances hyperspectral image (HSI) classification using **Topological Data Analysis (TDA)** and **bottleneck distance metrics**. By incorporating the human element of optimization and leveraging multidimensional topological features, we aim to achieve optimal model performance beyond traditional statistical approaches.

## Background

Machine learning models typically run until reaching a set equilibrium point. The human element is crucial for:
- Identifying topological patterns that pure statistical methods miss
- Using bottleneck distance to measure stability and robustness
- Optimizing hyperparameters based on topological feature preservation
- Ensuring the model captures essential geometric structures in hyperspectral data

## Key Innovation: Bottleneck Distance Optimization

**Bottleneck distance** measures the similarity between two persistence diagrams by finding the optimal matching between points. This provides:
- **Stability**: Small changes in data lead to small changes in persistence diagrams
- **Robustness**: Identifies features that persist across noise and perturbations
- **Optimization**: Guides model selection toward configurations that preserve important topological structures

## Architecture

```
model_b/
├── README.md
├── requirements.txt
├── config/
│   ├── model_config.yaml          # Model hyperparameters
│   └── topology_config.yaml       # TDA-specific parameters
├── src/
│   ├── data/
│   │   ├── data_loader.py         # HSI data loading utilities
│   │   ├── preprocessing.py       # Standard preprocessing
│   │   └── topology_extractor.py  # Topological feature extraction
│   ├── models/
│   │   ├── base_classifier.py     # Base classification models
│   │   ├── hybrid_models.py       # Models with topological features
│   │   └── topology_aware.py      # Topology-informed architectures
│   ├── topology/
│   │   ├── persistent_homology.py # Persistence diagram computation
│   │   ├── bottleneck_distance.py # Bottleneck distance calculations
│   │   ├── filtration.py          # Filtration construction methods
│   │   └── diagram_utils.py       # Utilities for persistence diagrams
│   ├── optimization/
│   │   ├── topology_optimizer.py  # Bottleneck distance-based optimization
│   │   ├── hyperparameter_tuning.py # Topology-informed hyperparameter search
│   │   └── model_selection.py     # Model selection using TDA metrics
│   ├── evaluation/
│   │   ├── metrics.py             # Combined traditional + topological metrics
│   │   ├── visualization.py       # Persistence diagrams, bottleneck matchings
│   │   └── comparison.py          # Comparative analysis tools
│   └── utils/
│       ├── logger.py              # Logging utilities
│       └── helpers.py             # General helper functions
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_topology_analysis.ipynb
│   └── 03_model_optimization.ipynb
├── experiments/
│   └── configs/                   # Experiment configurations
└── tests/
    └── unit/                      # Unit tests

```

## Methodology

### 1. Topological Feature Extraction
- Construct filtrations from hyperspectral data cubes
- Compute persistent homology (H0, H1, H2)
- Generate persistence diagrams for each sample

### 2. Bottleneck Distance Analysis
- Compute bottleneck distances between diagrams
- Identify stable topological features
- Use as regularization term in loss functions

### 3. Topology-Informed Optimization
- Evaluate model changes using bottleneck distance
- Select hyperparameters that minimize topological distortion
- Ensure learned representations preserve essential structures

### 4. Human-in-the-Loop Enhancement
- Analyze persistence diagrams to understand data geometry
- Identify which topological features correlate with classification accuracy
- Iteratively refine based on topological insights

## Key Features

✅ **Persistent Homology Integration**: Extract multi-scale topological features from HSI data
✅ **Bottleneck Distance Optimization**: Use topological stability as an optimization criterion
✅ **Hybrid Architecture**: Combine CNN/Transformer features with topological features
✅ **Comprehensive Evaluation**: Traditional metrics + topological metrics
✅ **Visualization Suite**: Persistence diagrams, bottleneck matchings, topological signatures
✅ **Modular Design**: Easy integration with existing HSI classification models

## Dependencies

- Python 3.8+
- PyTorch / TensorFlow
- scikit-learn
- numpy, scipy
- **GUDHI** or **giotto-tda**: For topological data analysis
- **Persim**: For persistence diagram analysis and bottleneck distance
- matplotlib, seaborn: For visualization

## Reference

This work builds upon the comprehensive collection of hyperspectral image classification models and incorporates recent advances in topological data analysis for improved performance and robustness.

## Research Foundation

This project is inspired by cutting-edge research in:
- [Persistent Homology on Grassmann Manifolds for Analysis of Hyperspectral Movies](https://link.springer.com/chapter/10.1007/978-3-319-39441-1_21)
- [Spectral-Spatial Center-Aware Bottleneck Transformer for Hyperspectral Image Classification](https://www.mdpi.com/2072-4292/16/12/2152)
- Recent advances in topological deep learning and persistent homology

## Sources

### Hyperspectral Classification Research:
- [Candy-CY Hyperspectral Image Classification Models](https://github.com/Candy-CY/Hyperspectral-Image-Classification-Models/blob/main/Model%20Description)
- [Spectral-Spatial Center-Aware Bottleneck Transformer](https://www.mdpi.com/2072-4292/16/12/2152)
- [Comprehensive Survey for HSI Classification](https://arxiv.org/html/2404.14955v4)

### Topological Data Analysis:
- [Persistent Homology on Grassmann Manifolds](https://link.springer.com/chapter/10.1007/978-3-319-39441-1_21)
- [TDA and Image Visibility Graph for Texture Classification](https://link.springer.com/article/10.1007/s13198-024-02272-4)
- [Topological Data Analysis Beyond Persistent Homology Review](https://link.springer.com/article/10.1007/s10462-025-11462-w)
- [NeurIPS 2024: Persistent Homology for High-dimensional Data](https://neurips.cc/virtual/2024/poster/96258)

## Contact

For questions about topological optimization approaches or collaboration opportunities, please refer to the original research papers and repositories listed above.

---

**Note**: This project emphasizes the critical role of human expertise in identifying when models have reached suboptimal equilibrium and using topological insights to guide them toward better solutions.
