# Implementation Guide: Topological Data Analysis for HSI Classification

## Overview

This guide explains how to implement and use the topological data analysis framework for hyperspectral image classification with bottleneck distance optimization.

## Table of Contents

1. [Quick Start](#quick-start)
2. [Understanding the Framework](#understanding-the-framework)
3. [Step-by-Step Implementation](#step-by-step-implementation)
4. [Optimization Strategies](#optimization-strategies)
5. [Interpreting Results](#interpreting-results)
6. [Best Practices](#best-practices)

---

## Quick Start

### Installation

```bash
# Clone the repository
cd /path/to/model_b

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
import yaml
import numpy as np
from src.data.topology_extractor import create_topology_extractor
from src.topology.persistent_homology import PersistentHomologyComputer
from src.topology.bottleneck_distance import BottleneckDistance
from src.optimization.topology_optimizer import TopologyOptimizer
from src.evaluation.metrics import ComprehensiveEvaluator
from src.evaluation.visualization import TopologyVisualizer

# Load configuration
with open('config/topology_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Create topology extractor
extractor = create_topology_extractor(config)

# Extract features from HSI patch
hsi_patch = np.random.randn(7, 7, 100)  # Example: 7x7 spatial, 100 bands
features, diagrams = extractor.extract_features(hsi_patch, return_diagrams=True)

# Visualize
visualizer = TopologyVisualizer(save_dir='./outputs')
visualizer.plot_persistence_diagram(diagrams, title="HSI Patch Topology")
```

---

## Understanding the Framework

### What is Persistent Homology?

Persistent homology captures **topological features** at multiple scales:

- **H₀ (0-dimensional)**: Connected components
  - In HSI: Spectral clusters, distinct material regions

- **H₁ (1-dimensional)**: Loops and cycles
  - In HSI: Circular patterns, boundaries between regions

- **H₂ (2-dimensional)**: Voids and cavities
  - In HSI: Complex 3D structures in spectral-spatial space

### What is Bottleneck Distance?

The **bottleneck distance** measures similarity between persistence diagrams:

```
d_bottleneck(D1, D2) = min over all matchings γ of max ||x - γ(x)||
```

**Why it matters for optimization:**

1. **Stability**: Small data changes → small topology changes
2. **Robustness**: Filters noise while preserving structure
3. **Optimization guide**: Measures if model preserves important features

### The Human Element

Machine learning models run until equilibrium. **Your role** as the human optimizer:

1. **Analyze** persistence diagrams to identify important features
2. **Decide** which topological structures are essential for classification
3. **Guide** the model to preserve these structures using bottleneck distance
4. **Evaluate** whether topology preservation improves performance

---

## Step-by-Step Implementation

### Step 1: Data Preparation

```python
# Example: Prepare HSI data
from src.data.topology_extractor import TopologyExtractor

# Configure extractor
extractor = TopologyExtractor(
    construction_method='spectral_spatial_hybrid',
    patch_size=7,
    max_dimension=2,
    filtration_type='rips'
)

# Extract patches from your HSI data
# hsi_data shape: (height, width, n_bands)
patches = []
labels = []

for i in range(height):
    for j in range(width):
        if has_label(i, j):
            patch = extract_patch(hsi_data, i, j, patch_size=7)
            label = get_label(i, j)
            patches.append(patch)
            labels.append(label)

# Extract topological features
topology_features, diagrams = extractor.extract_batch_features(
    patches,
    return_diagrams=True,
    n_jobs=-1  # Use all cores
)
```

### Step 2: Compute Class Prototypes

**Human insight**: Each class should have a characteristic topology.

```python
from src.optimization.topology_optimizer import TopologyOptimizer

optimizer = TopologyOptimizer()

# Compute prototype diagrams for each class
class_prototypes = optimizer.compute_class_prototypes(diagrams, labels)

# Visualize prototypes
visualizer = TopologyVisualizer()

for class_id, prototype_diagram in class_prototypes.items():
    visualizer.plot_persistence_diagram(
        prototype_diagram,
        title=f"Class {class_id} Topological Prototype"
    )
```

### Step 3: Build Topology-Aware Model

```python
import torch
import torch.nn as nn

class TopologyAwareClassifier(nn.Module):
    """
    HSI classifier that integrates topological features.
    """

    def __init__(self, n_spectral_bands, n_topology_features, n_classes):
        super().__init__()

        # Spectral-spatial feature extraction (CNN)
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(7, 3, 3)),
            nn.ReLU(),
            nn.BatchNorm3d(8),
            nn.Conv3d(8, 16, kernel_size=(5, 3, 3)),
            nn.ReLU(),
            nn.BatchNorm3d(16),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3)),
            nn.ReLU(),
            nn.Flatten()
        )

        # Topology feature processor
        self.topology_processor = nn.Sequential(
            nn.Linear(n_topology_features, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU()
        )

        # Fusion layer
        self.fusion = nn.Sequential(
            nn.Linear(cnn_output_dim + 64, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes)
        )

    def forward(self, spectral_spatial_input, topology_input):
        # Extract CNN features
        cnn_features = self.cnn(spectral_spatial_input)

        # Process topology features
        topo_features = self.topology_processor(topology_input)

        # Fuse and classify
        combined = torch.cat([cnn_features, topo_features], dim=1)
        output = self.fusion(combined)

        return output
```

### Step 4: Training with Topological Loss

```python
from src.optimization.topology_optimizer import create_topology_loss_function

# Standard classification loss
classification_loss = nn.CrossEntropyLoss()

# Create combined loss
combined_loss_fn = create_topology_loss_function(
    classification_loss,
    topology_weight=0.1,
    target_diagrams=class_prototypes
)

# Training loop
model = TopologyAwareClassifier(n_spectral_bands, n_topology_features, n_classes)
optimizer_torch = torch.optim.Adam(model.parameters(), lr=0.001)

topology_optimizer = TopologyOptimizer(bottleneck_weight=0.1)

for epoch in range(num_epochs):
    for batch_idx, (spectral_data, topology_data, labels) in enumerate(train_loader):
        # Forward pass
        outputs = model(spectral_data, topology_data)

        # Compute current batch diagrams
        current_diagrams = extract_diagrams_from_features(outputs)

        # Compute loss
        class_loss = classification_loss(outputs, labels)
        topo_loss = topology_optimizer.compute_topological_loss(
            current_diagrams,
            class_labels=labels
        )

        total_loss = class_loss + topo_loss

        # Backward pass
        optimizer_torch.zero_grad()
        total_loss.backward()
        optimizer_torch.step()

    # Monitor topological stability
    stability_metrics = topology_optimizer.update_stability_metrics(
        current_diagrams, epoch
    )

    print(f"Epoch {epoch}: Loss={total_loss:.4f}, "
          f"Topo Stability={stability_metrics['mean_change']:.4f}")

    # Check for early stopping based on topology
    if topology_optimizer.check_early_stopping(patience=10):
        print("Topological stability achieved. Stopping early.")
        break
```

### Step 5: Comprehensive Evaluation

```python
from src.evaluation.metrics import ComprehensiveEvaluator

# Prepare test data
test_diagrams = extract_diagrams(test_patches)
predictions = model.predict(test_data)

# Evaluate
evaluator = ComprehensiveEvaluator(class_names=['Class1', 'Class2', ...])

metrics = evaluator.evaluate_all(
    y_true=test_labels,
    y_pred=predictions,
    diagrams_true=test_diagrams,
    diagrams_pred=predicted_diagrams
)

# Print summary
evaluator.print_summary(metrics)

# Visualize results
visualizer.plot_comprehensive_report(
    metrics,
    diagrams_sample=test_diagrams[0],
    save_prefix='test_results'
)
```

---

## Optimization Strategies

### Strategy 1: Class-Specific Topology Targets

**When to use**: When different classes have distinct topological signatures.

```python
# Compute prototypes from training data
class_prototypes = topology_optimizer.compute_class_prototypes(
    train_diagrams,
    train_labels
)

# Use as targets during training
topology_optimizer = TopologyOptimizer(
    use_target_diagram=True,
    target_diagrams=class_prototypes,
    bottleneck_weight=0.15
)
```

### Strategy 2: Topology-Guided Hyperparameter Tuning

**When to use**: Finding optimal hyperparameters that preserve structure.

```python
from src.optimization.topology_optimizer import TopologyAwareHyperparameterOptimizer

# Define training function
def train_with_params(params, val_data):
    model = build_model(**params)
    # ... train model ...
    return {
        'accuracy': val_accuracy,
        'diagrams': val_diagrams
    }

# Optimize
hp_optimizer = TopologyAwareHyperparameterOptimizer(
    primary_metric='accuracy',
    topology_weight=0.3
)

best_params = None
best_score = 0

for trial_params in parameter_search_space:
    combined_score, metrics = hp_optimizer.evaluate_hyperparameters(
        train_with_params,
        trial_params,
        validation_data,
        reference_diagrams=train_diagrams
    )

    if combined_score > best_score:
        best_score = combined_score
        best_params = trial_params
```

### Strategy 3: Adaptive Topology Weight

**When to use**: Balance classification and topology preservation dynamically.

```python
# Start with high topology weight, decrease over time
initial_weight = 0.3
final_weight = 0.05
decay_epochs = 50

for epoch in range(num_epochs):
    # Adaptive weight
    topology_weight = final_weight + (initial_weight - final_weight) * \
                     np.exp(-epoch / decay_epochs)

    topology_optimizer.bottleneck_weight = topology_weight

    # Training continues...
```

### Strategy 4: Feature Selection via Persistence

**When to use**: Reduce dimensionality while preserving important features.

```python
from src.topology.persistent_homology import PersistentHomologyComputer

ph_computer = PersistentHomologyComputer()

# Compute persistence for each feature dimension
feature_importance = []

for feature_idx in range(n_features):
    feature_column = train_data[:, feature_idx].reshape(-1, 1)
    diagrams = ph_computer.compute_persistence_diagram(feature_column)

    # Important features have high persistence
    total_persistence = sum(
        np.sum(d[:, 1] - d[:, 0]) for d in diagrams.values() if len(d) > 0
    )

    feature_importance.append(total_persistence)

# Select top features
top_k_features = np.argsort(feature_importance)[-50:]
selected_data = train_data[:, top_k_features]
```

---

## Interpreting Results

### Understanding Persistence Diagrams

**Points far from diagonal = long-lived features = important structure**

```
Birth  Death  |  Persistence  |  Interpretation
----------------------------------------------
0.1    0.2    |  0.1          |  Noise (short-lived)
0.1    0.8    |  0.7          |  Significant feature
0.2    1.5    |  1.3          |  Very important structure
```

### Bottleneck Distance Interpretation

| Distance | Meaning | Action |
|----------|---------|--------|
| < 0.1 | Very similar topology | Structures well preserved |
| 0.1-0.3 | Moderate similarity | Acceptable preservation |
| 0.3-0.5 | Significant difference | Review model/preprocessing |
| > 0.5 | Very different topology | Major structure loss |

### Topology Preservation Score

```
Score = 1 / (1 + mean_bottleneck_distance)

Score > 0.8: Excellent preservation
Score 0.6-0.8: Good preservation
Score 0.4-0.6: Moderate preservation
Score < 0.4: Poor preservation (investigate!)
```

---

## Best Practices

### 1. Start Simple

- Begin with H₀ and H₁ (components and loops)
- Add H₂ only if needed (computationally expensive)

### 2. Validate Topology Makes Sense

```python
# Visualize sample diagrams for each class
for class_id in unique_classes:
    class_samples = [d for d, l in zip(diagrams, labels) if l == class_id]
    avg_diagram = topology_optimizer._compute_average_diagram(class_samples[:10])

    visualizer.plot_persistence_diagram(
        avg_diagram,
        title=f"Class {class_id} Average Topology"
    )
```

### 3. Monitor Stability

Always track topological stability during training:

```python
if epoch % 5 == 0:
    stability = topology_optimizer.update_stability_metrics(
        current_epoch_diagrams, epoch
    )

    if not stability['is_stable']:
        print(f"Warning: High topology change at epoch {epoch}")
        # Consider: reduce learning rate, adjust topology weight
```

### 4. Use Appropriate Filtration

- **Rips**: Fast, works for general point clouds
- **Alpha**: Better geometric accuracy, slower, for low-dimensional data
- **Cubical**: Best for image-like data (2D/3D grids)

### 5. Dimension Reduction

For high-dimensional HSI data (100+ bands), always use dimension reduction:

```yaml
# config/topology_config.yaml
filtration:
  dimension_reduction:
    enabled: true
    method: 'pca'
    n_components: 30  # Balance between speed and information
```

### 6. Computational Considerations

**Large datasets**: Use sampling

```yaml
filtration:
  sampling:
    enabled: true
    method: 'stratified'  # Preserve class distribution
    sample_size: 1000
```

**Parallel processing**: Enable multi-core

```python
features = extractor.extract_batch_features(
    patches,
    n_jobs=-1  # Use all available cores
)
```

---

## Troubleshooting

### Issue: Very high bottleneck distances

**Possible causes:**
1. Inappropriate filtration type
2. Wrong normalization
3. Model not learning topological structure

**Solutions:**
- Try different filtration methods
- Check data preprocessing
- Increase topology weight in loss
- Visualize diagrams to verify they make sense

### Issue: All persistence diagrams look the same

**Possible causes:**
1. Insufficient discriminative topology
2. Over-smoothing in preprocessing
3. Classes don't have distinct topological signatures

**Solutions:**
- Try different point cloud construction methods
- Reduce smoothing/filtering
- Consider if topology is appropriate for your data

### Issue: Training unstable with topology loss

**Possible causes:**
1. Topology weight too high
2. Incompatible with architecture

**Solutions:**
- Reduce bottleneck_weight to 0.01-0.05
- Use adaptive weight schedule
- Apply topology loss only to certain layers

---

## References

For theoretical background, see the research papers listed in README.md.

For questions or issues, please refer to the documentation or create an issue in the repository.

---

**Remember**: The goal is not just high accuracy, but models that learn **meaningful, stable structures** from the data. Topology provides the lens to see these structures.
