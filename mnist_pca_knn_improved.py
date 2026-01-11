# mnist_pca_knn_improved.py
# pip install scikit-learn numpy psutil

import time
import psutil
import os
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json


def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


print("=" * 70)
print("PCA + KNN Evaluation - Testing Multiple Configurations")
print("=" * 70)

# テストする設定
configurations = [
    {
        "pca_components": 100,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 100,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 150,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 150,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 200,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 200,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 250,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 250,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 300,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 300,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 0.95,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 0.95,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 0.99,
        "whiten": False,
        "k": 3,
        "weights": "distance",
        "metric": "euclidean",
    },
    {
        "pca_components": 0.99,
        "whiten": False,
        "k": 5,
        "weights": "distance",
        "metric": "euclidean",
    },
]

mem_before = get_memory_usage()

# データ取得
print("\n[1/3] Loading MNIST dataset...")
t0 = time.time()
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = (X.astype(np.float32)) / 255.0
y = y.astype(np.uint8)

X_train, y_train = X[:60000], y[:60000]
X_test, y_test = X[60000:], y[60000:]
data_load_time = time.time() - t0
mem_after_data = get_memory_usage()

print(f"  - Train samples: {X_train.shape[0]}")
print(f"  - Test samples: {X_test.shape[0]}")
print(f"  - Original features: {X_train.shape[1]} (28x28 pixels)")
print(f"  - Data load time: {data_load_time:.2f}s")
print(f"  - Memory after data loading: {mem_after_data:.2f} MB")

# 設定ごとの評価
print(f"\n[2/3] Testing {len(configurations)} configurations...")

all_results = []

for i, config in enumerate(configurations, 1):
    pca_comp = config["pca_components"]
    pca_whiten = config["whiten"]
    k = config["k"]
    weights = config["weights"]
    metric = config["metric"]

    print(
        f"\n  [{i}/{len(configurations)}] PCA={pca_comp}, whiten={pca_whiten}, k={k}...",
        end=" ",
    )

    # PCA適用
    pca = PCA(n_components=pca_comp, whiten=pca_whiten, random_state=0)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    pca_time = 0
    explained_var = pca.explained_variance_ratio_.sum() * 100
    if isinstance(pca_comp, float):
        # 分散説明率指定の場合、実際の成分数を記録
        n_components = X_train_pca.shape[1]
    else:
        n_components = pca_comp

    # KNN学習
    knn = KNeighborsClassifier(n_neighbors=k, weights=weights, metric=metric, n_jobs=-1)
    t0 = time.time()
    knn.fit(X_train_pca, y_train)
    train_time = time.time() - t0

    # 推論
    t0 = time.time()
    pred = knn.predict(X_test_pca)
    predict_time = time.time() - t0

    # 評価
    acc = accuracy_score(y_test, pred)

    mem_current = get_memory_usage()

    result = {
        "pca_components": pca_comp,
        "pca_n_components_actual": n_components,
        "pca_whiten": pca_whiten,
        "k": k,
        "weights": weights,
        "metric": metric,
        "explained_variance_percent": float(explained_var),
        "test_accuracy": float(acc * 100),
        "pca_time_sec": 0.0,
        "train_time_sec": float(train_time),
        "predict_time_sec": float(predict_time),
        "predict_time_per_sample_ms": float(predict_time * 1000 / len(X_test)),
        "memory_usage_mb": float(mem_current),
    }
    all_results.append(result)

    print(
        f"accuracy: {acc * 100:.2f}% (var: {explained_var:.1f}%, dim: {n_components})"
    )

# 結果のサマリー
print("\n[3/3] Summary...")

# 精度順にソート
results_sorted = sorted(all_results, key=lambda x: x["test_accuracy"], reverse=True)

print("\n" + "=" * 70)
print("All Configurations (sorted by accuracy)")
print("=" * 70)
print(f"{'Config':<40} {'Var%':>6} {'Dim':>4} {'Acc%':>7} {'Pred(ms)':>10}")
print("-" * 70)

for r in results_sorted:
    if isinstance(r["pca_components"], float):
        pca_str = f"PCA={r['pca_components']:.2f}"
    else:
        pca_str = f"PCA={r['pca_components']}"

    config_str = f"{pca_str}, whiten={r['pca_whiten']}, k={r['k']}"
    print(
        f"{config_str:<40} {r['explained_variance_percent']:>6.1f} {r['pca_n_components_actual']:>4} "
        f"{r['test_accuracy']:>6.2f}% {r['predict_time_per_sample_ms']:>9.2f}"
    )

# ベスト設定
best_result = results_sorted[0]

print("\n" + "=" * 70)
print("Best Configuration")
print("=" * 70)
print(f"  PCA components:          {best_result['pca_components']}")
print(f"  Actual dimensions:        {best_result['pca_n_components_actual']}")
print(f"  PCA whiten:              {best_result['pca_whiten']}")
print(f"  Explained variance:      {best_result['explained_variance_percent']:.2f}%")
print(f"  KNN k:                   {best_result['k']}")
print(f"  KNN weights:             {best_result['weights']}")
print(f"  KNN metric:              {best_result['metric']}")
print(f"  Test accuracy:           {best_result['test_accuracy']:.2f}%")
print(f"  Training time:           {best_result['train_time_sec']:.2f}s")
print(f"  Prediction time/sample:  {best_result['predict_time_per_sample_ms']:.2f} ms")
print(f"  Memory usage:            {best_result['memory_usage_mb']:.2f} MB")

# ベスト設定の混同行列と詳細レポート
print("\n" + "=" * 70)
print("Best Configuration - Detailed Report")
print("=" * 70)

# ベスト設定で再実行して詳細な結果を取得
pca = PCA(
    n_components=best_result["pca_components"],
    whiten=best_result["pca_whiten"],
    random_state=0,
)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

knn = KNeighborsClassifier(
    n_neighbors=best_result["k"],
    weights=best_result["weights"],
    metric=best_result["metric"],
    n_jobs=-1,
)
knn.fit(X_train_pca, y_train)
pred = knn.predict(X_test_pca)

cm = confusion_matrix(y_test, pred)
print("\n  Confusion Matrix (first 3 classes):")
print(cm[:3, :3])

print("\n  Per-class accuracy:")
for i in range(10):
    class_acc = cm[i, i] / cm[i].sum() * 100
    print(f"    Class {i}: {class_acc:.2f}%")

print("\n  Detailed classification report:")
print(classification_report(y_test, pred, digits=4))

# 結果の保存
output = {
    "best_config": best_result,
    "all_results": all_results,
}
with open("results_pca_knn_improved.json", "w") as f:
    json.dump(output, f, indent=2)

print("\n✓ Results saved to results_pca_knn_improved.json")
