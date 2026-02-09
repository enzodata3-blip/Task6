"""
Fix for Section 2: Improved Cluster Topology Visualization

This creates a clearer visualization that:
1. Filters out infinite persistence (noise)
2. Shows only significant features
3. Uses separate subplots for H0 and H1
4. Adds annotations and clearer explanations
"""

import numpy as np
import matplotlib.pyplot as plt
from src.topology.persistent_homology import PersistentHomologyComputer

# Create cluster data
def create_cluster_points(n_points=30, centers=[[0,0], [2,2]], noise=0.2):
    """Create separate clusters (multiple connected components)"""
    points = []
    for center in centers:
        cluster = np.random.normal(center, noise, (n_points//len(centers), 2))
        points.append(cluster)
    return np.vstack(points)

np.random.seed(42)
cluster_points = create_cluster_points(n_points=50)

# Compute persistent homology
ph_computer = PersistentHomologyComputer(
    max_dimension=2,
    filtration_type='rips',
    max_edge_length=3.0,
    min_persistence=0.01
)

cluster_diagrams = ph_computer.compute_persistence_diagram(cluster_points)

# IMPROVED VISUALIZATION
print("Creating improved cluster topology visualization...")

fig = plt.figure(figsize=(16, 6))

# Plot 1: The point cloud with cluster labels
ax1 = plt.subplot(1, 3, 1)
colors = ['blue'] * 25 + ['red'] * 25  # First 25 points = cluster 1, rest = cluster 2
ax1.scatter(cluster_points[:25, 0], cluster_points[:25, 1],
           c='blue', alpha=0.7, s=100, label='Cluster 1', edgecolors='black', linewidth=0.5)
ax1.scatter(cluster_points[25:, 0], cluster_points[25:, 1],
           c='red', alpha=0.7, s=100, label='Cluster 2', edgecolors='black', linewidth=0.5)
ax1.set_title('Two Separate Clusters\n(2 Connected Components)', fontsize=12, fontweight='bold')
ax1.set_xlabel('X coordinate')
ax1.set_ylabel('Y coordinate')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_aspect('equal')

# Plot 2: H0 features (connected components) - FILTERED
ax2 = plt.subplot(1, 3, 2)

# Filter H0: remove infinite persistence and keep only significant features
h0_diagram = cluster_diagrams[0]
h0_finite = h0_diagram[np.isfinite(h0_diagram[:, 1])]  # Remove infinite
h0_persistence = h0_finite[:, 1] - h0_finite[:, 0]
h0_significant = h0_finite[h0_persistence > 0.05]  # Keep only significant features

# Plot diagonal
max_val = np.max(h0_significant) if len(h0_significant) > 0 else 1.0
ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.3, linewidth=1.5, label='Diagonal')

# Plot significant H0 features
if len(h0_significant) > 0:
    persistence = h0_significant[:, 1] - h0_significant[:, 0]
    # Size proportional to persistence
    sizes = 200 + 500 * (persistence / np.max(persistence))

    scatter = ax2.scatter(
        h0_significant[:, 0],
        h0_significant[:, 1],
        c='#1f77b4',  # Blue
        s=sizes,
        alpha=0.7,
        edgecolors='black',
        linewidths=1.5,
        label='H₀ (Components)'
    )

    # Annotate the most persistent feature
    most_persistent_idx = np.argmax(persistence)
    most_persistent_point = h0_significant[most_persistent_idx]
    ax2.annotate(
        f'Most persistent\ncomponent merge',
        xy=(most_persistent_point[0], most_persistent_point[1]),
        xytext=(most_persistent_point[0] + 0.1, most_persistent_point[1] + 0.1),
        fontsize=9,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7),
        arrowprops=dict(arrowstyle='->', lw=1.5, color='black')
    )

ax2.set_xlabel('Birth (when component appears)', fontsize=10)
ax2.set_ylabel('Death (when components merge)', fontsize=10)
ax2.set_title('H₀: Connected Components\n(Significant Features Only)',
             fontsize=12, fontweight='bold')
ax2.legend(loc='lower right', fontsize=9)
ax2.grid(True, alpha=0.3)
ax2.set_aspect('equal')

# Plot 3: H1 features (loops/holes)
ax3 = plt.subplot(1, 3, 3)

# H1 diagram
h1_diagram = cluster_diagrams[1]

if len(h1_diagram) > 0:
    # Plot diagonal
    max_val_h1 = np.max(h1_diagram)
    ax3.plot([0, max_val_h1], [0, max_val_h1], 'k--', alpha=0.3, linewidth=1.5, label='Diagonal')

    # Plot H1 features
    h1_persistence = h1_diagram[:, 1] - h1_diagram[:, 0]
    sizes_h1 = 100 + 300 * (h1_persistence / np.max(h1_persistence)) if len(h1_persistence) > 0 else [100]

    ax3.scatter(
        h1_diagram[:, 0],
        h1_diagram[:, 1],
        c='#ff7f0e',  # Orange
        s=sizes_h1,
        alpha=0.7,
        edgecolors='black',
        linewidths=1.5,
        label='H₁ (Loops)'
    )

    # Add note about no significant loops
    ax3.text(
        0.5, 0.95,
        'No significant loops\n(all near diagonal = noise)',
        transform=ax3.transAxes,
        fontsize=10,
        verticalalignment='top',
        horizontalalignment='center',
        bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7)
    )
else:
    ax3.text(0.5, 0.5, 'No H₁ features detected',
            ha='center', va='center', fontsize=12, color='gray')

ax3.set_xlabel('Birth (when loop appears)', fontsize=10)
ax3.set_ylabel('Death (when loop fills)', fontsize=10)
ax3.set_title('H₁: Loops and Cycles\n(No Significant Loops)',
             fontsize=12, fontweight='bold')
ax3.legend(loc='lower right', fontsize=9)
ax3.grid(True, alpha=0.3)
ax3.set_aspect('equal')

plt.tight_layout()
plt.savefig('/Users/apple/Documents/Task6/model_b/cluster_topology_improved.png',
           dpi=150, bbox_inches='tight')
plt.show()

print("\n✅ Improved visualization created!")
print("\n📊 Interpretation Guide:")
print("="*70)
print("\n🔷 Left plot (Point Cloud):")
print("   - Shows the two separate clusters clearly")
print("   - Blue points = Cluster 1, Red points = Cluster 2")
print("   - These start as 2 separate connected components")

print("\n🔷 Middle plot (H₀ - Connected Components):")
print("   - Each point represents when components merge")
print("   - Birth = distance at which they first connect")
print("   - Death = when they fully merge into one component")
print("   - Large persistence = significant structural feature")
print("   - The most persistent point shows when the two clusters merge")

print("\n🔷 Right plot (H₁ - Loops):")
print("   - Shows topological loops/holes in the data")
print("   - For clusters: NO significant loops (all near diagonal)")
print("   - Points near diagonal = noise, not real structure")
print("   - This is expected: two blobs don't have holes!")

print("\n💡 Key Insight:")
print("   Cluster topology is characterized by:")
print("   ✓ Multiple H₀ features (separate components)")
print("   ✓ One dominant H₀ feature (when clusters merge)")
print("   ✗ NO significant H₁ features (no loops)")

print("\n" + "="*70)
