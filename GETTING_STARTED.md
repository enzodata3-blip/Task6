# Getting Started with Topological HSI Classification

## Welcome! 👋

This guide will help you quickly get started with using topological data analysis and bottleneck distance for optimizing hyperspectral image classification.

---

## Quick Setup (5 minutes)

### 1. Install Dependencies

```bash
cd /Users/apple/Documents/Task6/model_b

# Install core dependencies
pip install numpy scipy scikit-learn
pip install torch torchvision  # or tensorflow

# Install topological data analysis libraries
pip install gudhi
pip install giotto-tda
pip install persim
pip install ripser

# Install visualization and utilities
pip install matplotlib seaborn plotly
pip install pyyaml tqdm h5py
```

### 2. Verify Installation

```python
# test_installation.py
import numpy as np
import gudhi
import persim
from ripser import ripser

print("✅ All core libraries installed successfully!")

# Quick test
data = np.random.randn(50, 3)
result = ripser(data, maxdim=1)
print("✅ Persistent homology computation works!")

diagrams = result['dgms']
from persim import bottleneck
dist = bottleneck(diagrams[0], diagrams[0])
print(f"✅ Bottleneck distance computation works! (distance={dist:.4f})")
```

---

## Your First Topology Analysis (10 minutes)

### Example 1: Analyze a Simple Dataset

```python
import numpy as np
import yaml
import matplotlib.pyplot as plt

# Load configuration
with open('config/topology_config.yaml', 'r') as f:
    config = yaml.safe_load(f)

from src.data.topology_extractor import create_topology_extractor
from src.evaluation.visualization import TopologyVisualizer

# Create a synthetic HSI patch (7x7 spatial, 50 spectral bands)
np.random.seed(42)
hsi_patch = np.random.randn(7, 7, 50)

# Add some structure (a gradient in first few bands)
for i in range(7):
    for j in range(7):
        hsi_patch[i, j, :10] += i * 0.5 + j * 0.3

# Extract topological features
extractor = create_topology_extractor(config)
features, diagrams = extractor.extract_features(hsi_patch, return_diagrams=True)

print(f"Extracted {len(features)} topological features")
print(f"Persistence diagrams computed for dimensions: {list(diagrams.keys())}")

# Visualize
visualizer = TopologyVisualizer(save_dir='./outputs')
visualizer.plot_persistence_diagram(
    diagrams,
    title="My First Persistence Diagram",
    save_name="first_diagram.png"
)

# Understand the features
for dim, diagram in diagrams.items():
    n_features = len(diagram)
    if n_features > 0:
        persistence = diagram[:, 1] - diagram[:, 0]
        max_persistence = np.max(persistence)
        print(f"H{dim}: {n_features} features, max persistence: {max_persistence:.4f}")
```

**What you should see:**
- A plot with points representing topological features
- Points far from the diagonal = long-lived features = important structure
- Different colors for H₀ (connected components), H₁ (loops), H₂ (voids)

---

## Example 2: Compare Two HSI Patches (15 minutes)

```python
from src.topology.bottleneck_distance import BottleneckDistance
from src.topology.persistent_homology import PersistentHomologyComputer

# Create two different patches
patch1 = np.random.randn(7, 7, 50)
patch2 = np.random.randn(7, 7, 50)

# Add different structures
patch1[2:5, 2:5, :10] += 2.0  # A "blob" in the center
patch2[1:3, 1:3, :10] += 1.0  # Smaller blob in corner
patch2[4:6, 4:6, :10] += 1.0  # Another blob elsewhere

# Extract topology
features1, diagrams1 = extractor.extract_features(patch1, return_diagrams=True)
features2, diagrams2 = extractor.extract_features(patch2, return_diagrams=True)

# Compute bottleneck distance
calculator = BottleneckDistance()

for dim in diagrams1.keys():
    if dim in diagrams2:
        distance = calculator.compute(diagrams1[dim], diagrams2[dim])
        print(f"Bottleneck distance (H{dim}): {distance:.4f}")

# Visualize the difference
visualizer.plot_bottleneck_matching(
    diagrams1[1],  # Compare H₁ (loops)
    diagrams2[1],
    title="Bottleneck Matching Between Patches",
    save_name="bottleneck_comparison.png"
)
```

**What you should see:**
- Different bottleneck distances for different dimensions
- Larger distance = more different topology
- Matching lines showing how features correspond

**Interpretation:**
- Distance < 0.1: Very similar
- Distance 0.1-0.3: Moderately different
- Distance > 0.5: Very different structure

---

## Example 3: Classify with Topology (30 minutes)

### Step 1: Generate Synthetic Classes

```python
def generate_class_data(class_id, n_samples=50):
    """Generate synthetic HSI patches with class-specific topology."""
    patches = []

    for _ in range(n_samples):
        patch = np.random.randn(7, 7, 30)

        if class_id == 0:
            # Class 0: Central cluster
            patch[2:5, 2:5, :] += 3.0

        elif class_id == 1:
            # Class 1: Two separate clusters
            patch[1:3, 1:3, :] += 2.0
            patch[4:6, 4:6, :] += 2.0

        elif class_id == 2:
            # Class 2: Ring-like structure
            for i in range(7):
                for j in range(7):
                    dist = np.sqrt((i-3)**2 + (j-3)**2)
                    if 1.5 < dist < 2.5:
                        patch[i, j, :] += 2.0

        patches.append(patch)

    return patches

# Generate data
n_classes = 3
train_patches = []
train_labels = []

for class_id in range(n_classes):
    patches = generate_class_data(class_id, n_samples=30)
    train_patches.extend(patches)
    train_labels.extend([class_id] * len(patches))

print(f"Generated {len(train_patches)} training samples")
```

### Step 2: Extract Topology for All Samples

```python
from src.optimization.topology_optimizer import TopologyOptimizer

# Extract features and diagrams
print("Extracting topological features...")
train_features, train_diagrams = extractor.extract_batch_features(
    train_patches,
    return_diagrams=True,
    n_jobs=-1  # Use all CPU cores
)

print(f"Feature matrix shape: {train_features.shape}")

# Compute class prototypes
optimizer = TopologyOptimizer()
class_prototypes = optimizer.compute_class_prototypes(
    train_diagrams,
    train_labels
)

print(f"Computed prototypes for {len(class_prototypes)} classes")

# Visualize prototypes
for class_id, prototype_diagram in class_prototypes.items():
    visualizer.plot_persistence_diagram(
        prototype_diagram,
        title=f"Class {class_id} Topological Prototype",
        save_name=f"class_{class_id}_prototype.png"
    )
```

### Step 3: Simple Classification with Topology

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from src.evaluation.metrics import ComprehensiveEvaluator

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    train_features,
    train_labels,
    test_size=0.3,
    stratify=train_labels,
    random_state=42
)

# Train classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predict
y_pred = clf.predict(X_test)

# Evaluate
evaluator = ComprehensiveEvaluator(
    class_names=[f'Class {i}' for i in range(n_classes)]
)

# Get corresponding diagrams for test set
test_indices = [i for i in range(len(train_patches))
                if i not in train_test_split(range(len(train_patches)),
                                            test_size=0.3, random_state=42)[0]]
test_diagrams = [train_diagrams[i] for i in test_indices[:len(y_test)]]

# Since we don't have "predicted diagrams" in this simple example,
# let's just evaluate classification
class_metrics = evaluator.compute_classification_metrics(y_test, y_pred)

print("\n" + "="*60)
print("CLASSIFICATION RESULTS")
print("="*60)
print(f"Accuracy: {class_metrics['accuracy']:.4f}")
print(f"Weighted F1: {class_metrics['f1_weighted']:.4f}")
print(f"Cohen's Kappa: {class_metrics['kappa']:.4f}")

# Visualize confusion matrix
visualizer.plot_confusion_matrix(
    class_metrics['confusion_matrix'],
    class_names=[f'Class {i}' for i in range(n_classes)],
    save_name="confusion_matrix.png"
)
```

**Expected Results:**
- Accuracy > 0.8 (topology should help discriminate classes)
- Confusion matrix shows which classes are confused
- Class 2 (ring structure) should be easiest to identify (unique H₁ topology)

---

## Understanding Your Results

### Interpreting Persistence Diagrams

```python
def analyze_diagram(diagram, dimension):
    """Analyze a persistence diagram and print insights."""

    if len(diagram) == 0:
        print(f"H{dimension}: No features detected")
        return

    # Compute persistence (lifespan)
    persistence = diagram[:, 1] - diagram[:, 0]

    print(f"\nH{dimension} Analysis:")
    print(f"  Number of features: {len(diagram)}")
    print(f"  Mean persistence: {np.mean(persistence):.4f}")
    print(f"  Max persistence: {np.max(persistence):.4f}")
    print(f"  Total persistence: {np.sum(persistence):.4f}")

    # Find most significant features
    top_indices = np.argsort(persistence)[-3:]  # Top 3
    print(f"  Most significant features:")
    for idx in top_indices:
        birth, death = diagram[idx]
        pers = death - birth
        print(f"    Birth: {birth:.3f}, Death: {death:.3f}, Persistence: {pers:.3f}")

# Analyze each class prototype
for class_id, prototype in class_prototypes.items():
    print(f"\n{'='*60}")
    print(f"CLASS {class_id} TOPOLOGY")
    print('='*60)

    for dim in sorted(prototype.keys()):
        analyze_diagram(prototype[dim], dim)
```

### What Different Features Mean

**H₀ (Connected Components):**
- Number of features = number of clusters/regions
- High persistence = well-separated clusters
- Many short-lived features = noisy data

**H₁ (Loops/Cycles):**
- Captures circular or cyclic patterns
- Important for boundary detection
- High persistence = significant holes/voids in data

**H₂ (Voids):**
- 3D cavities in the point cloud
- Usually only meaningful in truly 3D spatial data
- Computationally expensive, often skipped

---

## Next Steps

### 1. Try with Real HSI Data

```python
# Load your HSI dataset
# Common formats: ENVI, MATLAB, HDF5

import scipy.io as sio

# Example: Load from .mat file
data = sio.loadmat('your_hsi_data.mat')
hsi_cube = data['data']  # Shape: (height, width, bands)
labels = data['labels']   # Shape: (height, width)

# Extract patches around labeled pixels
def extract_labeled_patches(hsi_cube, labels, patch_size=7):
    patches = []
    patch_labels = []

    half_size = patch_size // 2
    h, w, _ = hsi_cube.shape

    for i in range(half_size, h - half_size):
        for j in range(half_size, w - half_size):
            if labels[i, j] > 0:  # Has label
                patch = hsi_cube[
                    i-half_size:i+half_size+1,
                    j-half_size:j+half_size+1,
                    :
                ]
                patches.append(patch)
                patch_labels.append(labels[i, j])

    return patches, patch_labels

patches, patch_labels = extract_labeled_patches(hsi_cube, labels)
print(f"Extracted {len(patches)} patches")
```

### 2. Optimize Model with Topology

See **IMPLEMENTATION_GUIDE.md** for:
- Building topology-aware neural networks
- Training with bottleneck regularization
- Hyperparameter optimization
- Advanced techniques

### 3. Experiment with Settings

Try different configurations in `config/topology_config.yaml`:

```yaml
# Experiment 1: Only use H₀ and H₁
persistent_homology:
  max_dimension: 1  # Change from 2

# Experiment 2: Increase minimum persistence (filter more noise)
persistent_homology:
  min_persistence: 0.05  # Change from 0.01

# Experiment 3: Try different construction methods
filtration:
  construction_method: 'grassmann'  # Instead of 'spectral_spatial_hybrid'

# Experiment 4: Adjust topology weight in optimization
optimization:
  bottleneck_weight: 0.15  # Change from 0.1
```

### 4. Read the Documentation

- **ANALYSIS_SUMMARY.md**: Deep dive into how this improves statistical analysis
- **IMPLEMENTATION_GUIDE.md**: Comprehensive implementation details
- **README.md**: Project overview and architecture

---

## Common Issues and Solutions

### Issue 1: "Import Error: No module named gudhi"

**Solution:**
```bash
pip install gudhi
# If that fails on Mac:
brew install cmake
pip install gudhi
```

### Issue 2: Computation is very slow

**Solutions:**
1. Reduce point cloud size with sampling:
   ```yaml
   filtration:
     sampling:
       enabled: true
       sample_size: 500  # Reduce from 1000
   ```

2. Use dimension reduction:
   ```yaml
   filtration:
     dimension_reduction:
       enabled: true
       n_components: 30  # Reduce from 50
   ```

3. Lower maximum dimension:
   ```yaml
   persistent_homology:
     max_dimension: 1  # Instead of 2
   ```

4. Use parallel processing:
   ```python
   features = extractor.extract_batch_features(
       patches,
       n_jobs=-1  # Use all cores
   )
   ```

### Issue 3: All diagrams look the same

**Possible causes:**
- Data lacks topological variety
- Construction method doesn't capture relevant structure
- Over-smoothing in preprocessing

**Solutions:**
- Try different construction methods
- Visualize raw point clouds first
- Check if your data has meaningful geometric structure

### Issue 4: High bottleneck distances during training

**This might be okay!** But check:
1. Is the model learning? (Is loss decreasing?)
2. Are distances stabilizing? (Use `compute_stability()`)
3. Does visualization show the model is capturing structure?

If distances are always > 1.0 and increasing:
- Reduce topology weight
- Check your target diagrams are reasonable
- Ensure model architecture can preserve topology

---

## Getting Help

1. **Check documentation**: Read IMPLEMENTATION_GUIDE.md and ANALYSIS_SUMMARY.md
2. **Visualize everything**: When in doubt, plot diagrams and matchings
3. **Start simple**: Begin with H₀ and H₁, add complexity gradually
4. **Verify installation**: Run the test script above

---

## Success Checklist

- [ ] Installed all dependencies
- [ ] Ran first topology analysis
- [ ] Computed bottleneck distance
- [ ] Extracted features from HSI patches
- [ ] Visualized persistence diagrams
- [ ] Computed class prototypes
- [ ] Trained a simple classifier
- [ ] Understood how to interpret results

Once you've completed these, you're ready for advanced usage!

**Next**: Read IMPLEMENTATION_GUIDE.md for production-ready implementations.

---

**Remember**: Topological data analysis adds a new dimension to understanding your data.
Take time to visualize and interpret - the insights are worth it! 🎯
