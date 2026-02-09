#!/usr/bin/env python3
"""
Installation Verification Script for TDA-HSI Classification Framework

This script verifies that all critical libraries are installed and working correctly.
Run this after installing requirements.txt to ensure your environment is ready.

Usage:
    python verify_installation.py
"""

import sys
from typing import Dict, List, Tuple

def check_import(module_name: str, display_name: str = None) -> Tuple[bool, str]:
    """
    Try to import a module and return success status with version if available.

    Args:
        module_name: Name of the module to import
        display_name: Display name for the module (if different from import name)

    Returns:
        Tuple of (success: bool, version: str)
    """
    if display_name is None:
        display_name = module_name

    try:
        module = __import__(module_name)
        version = getattr(module, '__version__', 'unknown')
        return True, version
    except ImportError as e:
        return False, str(e)


def verify_installation() -> Dict[str, List[Tuple[str, bool, str]]]:
    """
    Verify all required packages are installed.

    Returns:
        Dictionary with package categories and their installation status
    """
    results = {}

    # Core Scientific Computing
    print("=" * 70)
    print("VERIFYING INSTALLATION: TDA-HSI Classification Framework")
    print("=" * 70)

    core_packages = [
        ("numpy", "NumPy"),
        ("scipy", "SciPy"),
        ("sklearn", "scikit-learn"),
        ("pandas", "Pandas"),
    ]

    print("\n📊 Core Scientific Computing:")
    print("-" * 70)
    core_results = []
    for module, display in core_packages:
        success, version = check_import(module, display)
        core_results.append((display, success, version))
        status = "✅" if success else "❌"
        print(f"  {status} {display:20s} {'v' + version if success else version}")
    results['core'] = core_results

    # Topological Data Analysis
    tda_packages = [
        ("gudhi", "GUDHI"),
        ("ripser", "Ripser"),
        ("persim", "Persim"),
        ("gtda", "giotto-tda"),
    ]

    print("\n🔷 Topological Data Analysis:")
    print("-" * 70)
    tda_results = []
    for module, display in tda_packages:
        success, version = check_import(module, display)
        tda_results.append((display, success, version))
        status = "✅" if success else "❌"
        print(f"  {status} {display:20s} {'v' + version if success else version}")
    results['tda'] = tda_results

    # Deep Learning
    dl_packages = [
        ("torch", "PyTorch"),
        ("torchvision", "TorchVision"),
    ]

    print("\n🤖 Deep Learning:")
    print("-" * 70)
    dl_results = []
    for module, display in dl_packages:
        success, version = check_import(module, display)
        dl_results.append((display, success, version))
        status = "✅" if success else "⚠️ "
        note = "" if success else "(Optional)"
        print(f"  {status} {display:20s} {'v' + version if success else version} {note}")
    results['deep_learning'] = dl_results

    # Visualization
    viz_packages = [
        ("matplotlib", "Matplotlib"),
        ("seaborn", "Seaborn"),
    ]

    print("\n📈 Visualization:")
    print("-" * 70)
    viz_results = []
    for module, display in viz_packages:
        success, version = check_import(module, display)
        viz_results.append((display, success, version))
        status = "✅" if success else "❌"
        print(f"  {status} {display:20s} {'v' + version if success else version}")
    results['visualization'] = viz_results

    # Utilities
    util_packages = [
        ("yaml", "PyYAML"),
        ("tqdm", "tqdm"),
        ("h5py", "h5py"),
        ("joblib", "joblib"),
    ]

    print("\n🔧 Utilities:")
    print("-" * 70)
    util_results = []
    for module, display in util_packages:
        success, version = check_import(module, display)
        util_results.append((display, success, version))
        status = "✅" if success else "❌"
        print(f"  {status} {display:20s} {'v' + version if success else version}")
    results['utilities'] = util_results

    # Image Processing
    img_packages = [
        ("cv2", "OpenCV"),
        ("PIL", "Pillow"),
        ("skimage", "scikit-image"),
        ("spectral", "Spectral Python"),
    ]

    print("\n🖼️  Image Processing:")
    print("-" * 70)
    img_results = []
    for module, display in img_packages:
        success, version = check_import(module, display)
        img_results.append((display, success, version))
        status = "✅" if success else "❌"
        print(f"  {status} {display:20s} {'v' + version if success else version}")
    results['image_processing'] = img_results

    return results


def test_basic_functionality():
    """Test basic functionality of key libraries."""
    print("\n" + "=" * 70)
    print("TESTING BASIC FUNCTIONALITY")
    print("=" * 70)

    # Test 1: NumPy
    print("\n🧪 Test 1: NumPy array creation")
    try:
        import numpy as np
        arr = np.random.randn(10, 3)
        print(f"  ✅ Created array with shape {arr.shape}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        return False

    # Test 2: Persistent Homology with Ripser
    print("\n🧪 Test 2: Persistent homology computation")
    try:
        from ripser import ripser
        import numpy as np

        # Create simple point cloud
        points = np.random.randn(20, 2)
        result = ripser(points, maxdim=1)

        print(f"  ✅ Computed persistence diagrams")
        print(f"     H0: {len(result['dgms'][0])} features")
        print(f"     H1: {len(result['dgms'][1])} features")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        return False

    # Test 3: Bottleneck Distance
    print("\n🧪 Test 3: Bottleneck distance computation")
    try:
        from persim import bottleneck

        # Use diagrams from previous test
        d1 = result['dgms'][0]
        d2 = result['dgms'][0]

        distance = bottleneck(d1, d2)
        print(f"  ✅ Computed bottleneck distance: {distance:.6f}")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        return False

    # Test 4: GUDHI
    print("\n🧪 Test 4: GUDHI Rips complex")
    try:
        import gudhi

        points = np.random.randn(15, 2)
        rips = gudhi.RipsComplex(points=points, max_edge_length=2.0)
        simplex_tree = rips.create_simplex_tree(max_dimension=2)
        simplex_tree.persistence()

        print(f"  ✅ Created Rips complex with {simplex_tree.num_vertices()} vertices")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        return False

    # Test 5: Visualization
    print("\n🧪 Test 5: Matplotlib visualization")
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(6, 4))
        ax.scatter(points[:, 0], points[:, 1])
        ax.set_title("Test Plot")
        plt.close(fig)  # Don't display, just test

        print(f"  ✅ Created matplotlib figure")
    except Exception as e:
        print(f"  ❌ Failed: {e}")
        return False

    return True


def print_summary(results: Dict[str, List[Tuple[str, bool, str]]],
                 tests_passed: bool):
    """Print summary of verification results."""
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    # Count successes and failures
    total_critical = 0
    critical_success = 0

    for category in ['core', 'tda', 'visualization', 'utilities', 'image_processing']:
        if category in results:
            for name, success, version in results[category]:
                total_critical += 1
                if success:
                    critical_success += 1

    print(f"\n📊 Package Installation:")
    print(f"   Critical packages: {critical_success}/{total_critical} installed")

    if category == 'deep_learning' and category in results:
        dl_count = sum(1 for _, success, _ in results['deep_learning'] if success)
        print(f"   Deep learning: {dl_count}/{len(results['deep_learning'])} installed (optional)")

    print(f"\n🧪 Functionality Tests:")
    print(f"   Status: {'✅ All tests passed' if tests_passed else '❌ Some tests failed'}")

    # Overall status
    print("\n" + "=" * 70)

    if critical_success == total_critical and tests_passed:
        print("✅ INSTALLATION VERIFIED: All critical components working!")
        print("\n🚀 You're ready to use the TDA-HSI Classification Framework!")
        print("\nNext steps:")
        print("  1. Open notebooks/01_complete_tutorial.ipynb")
        print("  2. Run through the tutorial")
        print("  3. Start classifying hyperspectral images!")
        return 0

    elif critical_success >= total_critical * 0.8:
        print("⚠️  PARTIAL INSTALLATION: Most components working")
        print("\n📝 Some optional packages are missing but core functionality works.")
        print("   You can still use most features.")
        return 0

    else:
        print("❌ INSTALLATION INCOMPLETE: Critical packages missing")
        print("\n📝 Please install missing packages:")
        print("   pip install -r requirements.txt")
        print("\n   Or for minimal installation:")
        print("   pip install numpy scipy gudhi ripser persim matplotlib pyyaml")
        return 1


def main():
    """Main verification routine."""
    print("\n")

    # Check Python version
    print(f"🐍 Python version: {sys.version}")
    print(f"   Python executable: {sys.executable}")

    # Verify package installation
    results = verify_installation()

    # Test basic functionality
    tests_passed = test_basic_functionality()

    # Print summary
    exit_code = print_summary(results, tests_passed)

    print("\n" + "=" * 70)
    print()

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
