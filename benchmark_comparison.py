# benchmark_comparison.py
# Compares KNN and PCA+KNN results and generates a comparison summary

import json
import os

print("=" * 70)
print("MNIST Benchmark: KNN vs CNN Comparison")
print("=" * 70)

# Load KNN results
knn_results = {}
if os.path.exists("results_knn.json"):
    with open("results_knn.json", "r") as f:
        knn_results = json.load(f)

# Load PCA+KNN results
pca_knn_results = {}
if os.path.exists("results_pca_knn_improved.json"):
    with open("results_pca_knn_improved.json", "r") as f:
        improved_data = json.load(f)
        pca_knn_results = improved_data["best_config"]
        # Format to match existing structure
        pca_knn_results["model"] = "PCA (improved) + KNN"
        pca_knn_results["original_features"] = 784
elif os.path.exists("results_pca_knn.json"):
    with open("results_pca_knn.json", "r") as f:
        pca_knn_results = json.load(f)

# CNN results (from the book description)
cnn_results = {
    "model": "CNN (VGG-style)",
    "test_accuracy": "99.38%",
    "architecture": [
        "3x3 Conv (16) -> ReLU",
        "3x3 Conv (16) -> ReLU -> MaxPool",
        "3x3 Conv (32) -> ReLU",
        "3x3 Conv (32) -> ReLU -> MaxPool",
        "3x3 Conv (64) -> ReLU",
        "3x3 Conv (64) -> ReLU -> MaxPool",
        "Dense -> ReLU -> Dropout",
        "Dense -> ReLU -> Dropout",
        "Dense -> Softmax",
    ],
    "optimizer": "Adam",
    "initialization": "He initialization",
    "training_time_hours": ">0.5 (estimated)",
}

print("\n" + "=" * 70)
print("Performance Comparison Table")
print("=" * 70)

# Accuracy comparison table
print(
    "\n| Model                | Test Accuracy | Features     | Train Time | Predict Time/sample |"
)
print(
    "|----------------------|---------------|--------------|------------|---------------------|"
)

knn_acc_str = knn_results.get("test_accuracy", "0%")
knn_acc = (
    float(knn_acc_str.rstrip("%"))
    if isinstance(knn_acc_str, str)
    else float(knn_acc_str)
)

pca_knn_acc_str = pca_knn_results.get("test_accuracy", "0%")
pca_knn_acc = (
    float(pca_knn_acc_str.rstrip("%"))
    if isinstance(pca_knn_acc_str, str)
    else float(pca_knn_acc_str)
)

cnn_acc = 99.38

knn_pred = float(knn_results.get("predict_time_per_sample_ms", "0"))
pca_knn_pred = float(pca_knn_results.get("predict_time_per_sample_ms", "0"))

# Get actual PCA components
pca_comp = pca_knn_results.get(
    "pca_n_components_actual", pca_knn_results.get("pca_components", "64")
)
pca_var = pca_knn_results.get("explained_variance_percent", 0)

print(
    f"| KNN (k=3)                 | {knn_results.get('test_accuracy', 'N/A'):>13} | {knn_results.get('features', '784'):>12} | {knn_results.get('train_time_sec', 'N/A'):>10}s | {knn_results.get('predict_time_per_sample_ms', 'N/A'):>19} ms |"
)
print(
    f"| PCA ({pca_comp}, {pca_var:.0f}%var) + KNN (k=3) | {pca_knn_results.get('test_accuracy', 'N/A'):>13} | {pca_comp:>12} | {pca_knn_results.get('train_time_sec', 'N/A'):>10}s | {pca_knn_results.get('predict_time_per_sample_ms', 'N/A'):>19} ms |"
)
print(
    f"| CNN (VGG-style)           | {cnn_results['test_accuracy']:>13} | ~600K params | >0.5 hours | <1 ms (fast)         |"
)

# Accuracy gap analysis
print("\n" + "=" * 70)
print("Accuracy Gap Analysis")
print("=" * 70)

knn_to_cnn = cnn_acc - knn_acc
pca_knn_to_cnn = cnn_acc - pca_knn_acc

print(f"\nKNN to CNN improvement:      +{knn_to_cnn:.2f}% points")
print(f"PCA+KNN to CNN improvement:  +{pca_knn_to_cnn:.2f}% points")

# Speed comparison
knn_train = float(knn_results.get("train_time_sec", "0"))
pca_knn_train = float(pca_knn_results.get("train_time_sec", "0"))
pca_time = float(pca_knn_results.get("pca_time_sec", "0"))

print("\n" + "=" * 70)
print("Training Speed Comparison")
print("=" * 70)
print(f"\nKNN training time:           {knn_train:.2f}s")
print(f"PCA transformation time:      {pca_time:.2f}s")
print(f"PCA+KNN training time:       {pca_knn_train:.2f}s")
print(f"CNN training time:           >30 min (estimated)")
print(f"\nKNN is approximately {30 * 60 / knn_train:.0f}x faster to train than CNN")

# Memory comparison
knn_mem = float(knn_results.get("memory_usage_mb", "0"))
pca_knn_mem = float(pca_knn_results.get("memory_usage_mb", "0"))

print("\n" + "=" * 70)
print("Memory Usage Comparison")
print("=" * 70)
print(f"\nKNN memory usage:            {knn_mem:.2f} MB")
print(f"PCA+KNN memory usage:        {pca_knn_mem:.2f} MB")
print(f"CNN memory usage:            ~50-100 MB (model + training)")

# Historical timeline
print("\n" + "=" * 70)
print("Historical Timeline")
print("=" * 70)

timeline = [
    ("1951", "KNN (k-Nearest Neighbors)", "Fix & Hodges", "Instance-based learning"),
    ("1994", "MNIST Dataset Created", "LeCun et al.", "Standard benchmark"),
    ("2014", "VGG Architecture", "Simonyan & Zisserman", "3x3 conv design"),
    ("2014", "Dropout", "Srivastava et al.", "Regularization"),
    ("2014", "Adam Optimizer", "Kingma & Ba", "Adaptive learning rate"),
    ("2015", "He Initialization", "He et al.", "Weight initialization for ReLU"),
]

print(
    "\n| Year | Technique            | Authors             | Description                         |"
)
print(
    "|------|----------------------|---------------------|-------------------------------------|"
)
for year, technique, authors, description in timeline:
    print(f"| {year:4} | {technique:20} | {authors:19} | {description:35} |")

print("\n" + "=" * 70)
print("Key Insights")
print("=" * 70)

pca_knn_vs_knn = pca_knn_acc - knn_acc
knn_to_cnn = cnn_acc - knn_acc
pca_knn_to_cnn = cnn_acc - pca_knn_acc

print(
    f"\n1. PCA+KNN ({pca_comp} components, whiten=False) achieves {pca_knn_acc:.2f}% accuracy"
)
print(f"2. Improved PCA+KNN outperforms basic KNN by +{pca_knn_vs_knn:.2f}% points")
print(
    f"3. CNN significantly outperforms both: +{knn_to_cnn:.2f}% vs KNN, +{pca_knn_to_cnn:.2f}% vs PCA+KNN"
)
print("4. KNN trains in seconds, CNN requires hours")
print("5. CNN inference is much faster than KNN (constant time)")
print("6. The CNN uses modern techniques (2014-2015) while KNN dates to 1951")
print("7. CNN's hierarchical feature learning enables higher accuracy")

# Add PCA improvement analysis
if pca_knn_vs_knn > 0:
    print(f"\n" + "=" * 70)
    print("PCA+KNN Improvement Analysis")
    print("=" * 70)
    print(f"\nOriginal PCA+KNN (64 components, whiten=True): 96.05%")
    print(f"Improved PCA+KNN ({pca_comp} components, whiten=False): {pca_knn_acc:.2f}%")
    print(f"Improvement: +{pca_knn_acc - 96.05:.2f}% points")
    print(f"\nKey changes:")
    print(f"  - Increased components: 64 → {pca_comp}")
    print(f"  - Disabled whitening: True → False")
    print(
        f"  - Result: Better accuracy while reducing dimensionality (784 → {pca_comp})"
    )
    print(f"  - Memory savings: {knn_mem:.0f} MB → {pca_knn_mem:.0f} MB")

# Save comparison summary
summary = {
    "knn_results": knn_results,
    "pca_knn_results": pca_knn_results,
    "cnn_results": cnn_results,
    "accuracy_gap_knn_cnn": f"{knn_to_cnn:.2f}%",
    "accuracy_gap_pca_knn_cnn": f"{pca_knn_to_cnn:.2f}%",
    "accuracy_gap_pca_knn_vs_knn": f"{pca_knn_vs_knn:.2f}%",
    "training_speedup": f"{30 * 60 / knn_train:.0f}x",
    "pca_improvement_note": f"Improved PCA+KNN ({pca_comp} comps, whiten=False) outperforms basic KNN by +{pca_knn_vs_knn:.2f}%",
}

with open("benchmark_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n✓ Comparison summary saved to benchmark_summary.json")
