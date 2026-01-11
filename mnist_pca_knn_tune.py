# mnist_pca_knn_tune.py
# pip install scikit-learn numpy

import time
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
import json

print("=" * 60)
print("PCA + KNN Hyperparameter Tuning on MNIST")
print("=" * 60)

# データ取得
print("\n[1/3] Loading MNIST dataset...")
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = (X.astype(np.float32)) / 255.0
y = y.astype(np.uint8)

X_train, y_train = X[:60000], y[:60000]
X_test, y_test = X[60000:], y[60000:]
print(f"  - Train samples: {X_train.shape[0]}")
print(f"  - Test samples: {X_test.shape[0]}")

# ハイパーパラメータ探索
print("\n[2/3] Hyperparameter grid search...")
print("  Testing configurations (this may take a while)...")

param_grid = {
    "pca__n_components": [50, 64, 100, 150, 200],
    "pca__whiten": [False, True],
    "knn__n_neighbors": [1, 3, 5, 7],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

best_score = 0
best_params = None
results = []

total_configs = (
    len(param_grid["pca__n_components"])
    * len(param_grid["pca__whiten"])
    * len(param_grid["knn__n_neighbors"])
    * len(param_grid["knn__weights"])
    * len(param_grid["knn__metric"])
)
current_config = 0

for pca_comp in param_grid["pca__n_components"]:
    for pca_whiten in param_grid["pca__whiten"]:
        for k in param_grid["knn__n_neighbors"]:
            for weights in param_grid["knn__weights"]:
                for metric in param_grid["knn__metric"]:
                    current_config += 1
                    print(
                        f"  [{current_config}/{total_configs}] "
                        f"PCA={pca_comp}, whiten={pca_whiten}, k={k}, "
                        f"weights={weights}, metric={metric}"
                    )

                    # Pipeline作成
                    pipeline = Pipeline(
                        [
                            (
                                "pca",
                                PCA(
                                    n_components=pca_comp,
                                    whiten=pca_whiten,
                                    random_state=0,
                                ),
                            ),
                            (
                                "knn",
                                KNeighborsClassifier(
                                    n_neighbors=k,
                                    weights=weights,
                                    metric=metric,
                                    n_jobs=-1,
                                ),
                            ),
                        ]
                    )

                    try:
                        # 交差検証（3-fold、より高速）
                        cv_scores = cross_val_score(
                            pipeline, X_train, y_train, cv=3, n_jobs=-1
                        )
                        mean_score = cv_scores.mean()
                        std_score = cv_scores.std()

                        result = {
                            "pca_components": pca_comp,
                            "pca_whiten": pca_whiten,
                            "k": k,
                            "weights": weights,
                            "metric": metric,
                            "cv_accuracy_mean": mean_score,
                            "cv_accuracy_std": std_score,
                        }
                        results.append(result)

                        if mean_score > best_score:
                            best_score = mean_score
                            best_params = result.copy()
                            print(
                                f"    → New best! CV accuracy: {mean_score * 100:.2f}%"
                            )
                    except Exception as e:
                        print(f"    → Error: {e}")

print("\n[3/3] Results...")

# ベスト設定の表示
print("\n" + "=" * 60)
print("Best Configuration")
print("=" * 60)
print(f"  PCA components:     {best_params['pca_components']}")
print(f"  PCA whiten:         {best_params['pca_whiten']}")
print(f"  KNN k:              {best_params['k']}")
print(f"  KNN weights:        {best_params['weights']}")
print(f"  KNN metric:         {best_params['metric']}")
print(
    f"  CV accuracy:        {best_params['cv_accuracy_mean'] * 100:.2f}% ± {best_params['cv_accuracy_std'] * 100:.2f}%"
)

# トップ5の結果
print("\n" + "=" * 60)
print("Top 5 Configurations")
print("=" * 60)
results_sorted = sorted(results, key=lambda x: x["cv_accuracy_mean"], reverse=True)[:5]
for i, r in enumerate(results_sorted, 1):
    print(
        f"\n{i}. PCA={r['pca_components']}, whiten={r['pca_whiten']}, k={r['k']}, "
        f"weights={r['weights']}, metric={r['metric']}"
    )
    print(
        f"   CV accuracy: {r['cv_accuracy_mean'] * 100:.2f}% ± {r['cv_accuracy_std'] * 100:.2f}%"
    )

# 結果を保存
output = {
    "best_params": best_params,
    "all_results": results,
}
with open("pca_knn_tuning_results.json", "w") as f:
    json.dump(output, f, indent=2)

print("\n✓ Tuning results saved to pca_knn_tuning_results.json")
