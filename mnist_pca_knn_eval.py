# mnist_pca_knn_eval.py
# pip install scikit-learn numpy psutil

import time
import psutil
import os
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json


def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


print("=" * 60)
print("PCA + KNN Evaluation on MNIST Dataset")
print("=" * 60)

# 設定
pca_components = 64
use_whiten = True  # Trueで正規化（kNNで効くことがある）

print(f"\nConfiguration:")
print(f"  - PCA components: {pca_components}")
print(f"  - PCA whiten: {use_whiten}")

# Initial memory
mem_before = get_memory_usage()

# 1) データ取得
print("\n[1/6] Loading MNIST dataset...")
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

# 2) PCAのみ実行（時間計測）
print("\n[2/6] Fitting PCA on training data...")
pca = PCA(n_components=pca_components, whiten=use_whiten, random_state=0)
t0 = time.time()
X_train_pca = pca.fit_transform(X_train)
pca_time = time.time() - t0
mem_after_pca = get_memory_usage()

print(f"  - PCA fit time: {pca_time:.2f}s")
print(f"  - Explained variance ratio: {pca.explained_variance_ratio_.sum() * 100:.2f}%")
print(f"  - Effective dimensions: {X_train_pca.shape[1]}")
print(f"  - Memory after PCA: {mem_after_pca:.2f} MB")

# 3) KNN学習（PCA後のデータ）
print("\n[3/6] Training KNN on PCA-transformed data...")
knn = KNeighborsClassifier(
    n_neighbors=3,
    weights="distance",
    metric="euclidean",
    n_jobs=-1,
)
t0 = time.time()
knn.fit(X_train_pca, y_train)
train_time = time.time() - t0
mem_after_train = get_memory_usage()

print(f"  - KNN training time: {train_time:.2f}s")
print(f"  - Memory after training: {mem_after_train:.2f} MB")

# 4) 推論（PCA + KNN）
print("\n[4/6] Running inference with Pipeline...")
clf = Pipeline(
    [
        ("pca", pca),
        ("knn", knn),
    ]
)

t0 = time.time()
pred = clf.predict(X_test)
predict_time = time.time() - t0
mem_after_pred = get_memory_usage()

print(f"  - Total prediction time: {predict_time:.2f}s")
print(f"  - Average time per sample: {predict_time * 1000 / len(X_test):.2f} ms")
print(f"  - Memory after prediction: {mem_after_pred:.2f} MB")

# 5) 評価
print("\n[5/6] Computing metrics...")
acc = accuracy_score(y_test, pred)
print(f"  - Test accuracy: {acc * 100:.2f}%")

# 混同行列
cm = confusion_matrix(y_test, pred)
print("\n  Confusion Matrix (first 3 classes):")
print(cm[:3, :3])

# 各クラスの精度
print("\n  Per-class accuracy:")
for i in range(10):
    class_acc = cm[i, i] / cm[i].sum() * 100
    print(f"    Class {i}: {class_acc:.2f}%")

# 6) 詳細レポート
print("\n[6/6] Detailed classification report:")
print(classification_report(y_test, pred, digits=4))

# まとめ
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
summary = {
    "dataset": "MNIST",
    "train_samples": 60000,
    "test_samples": 10000,
    "original_features": 784,
    "pca_components": pca_components,
    "pca_whiten": use_whiten,
    "explained_variance_percent": f"{pca.explained_variance_ratio_.sum() * 100:.2f}",
    "model": "PCA + KNN (k=3, weighted)",
    "test_accuracy": f"{acc * 100:.2f}%",
    "data_load_time_sec": f"{data_load_time:.2f}",
    "pca_time_sec": f"{pca_time:.2f}",
    "train_time_sec": f"{train_time:.2f}",
    "predict_time_sec": f"{predict_time:.2f}",
    "predict_time_per_sample_ms": f"{predict_time * 1000 / len(X_test):.2f}",
    "memory_usage_mb": f"{mem_after_pred:.2f}",
}

for key, value in summary.items():
    print(f"{key}: {value}")

# 結果をJSONで保存
with open("results_pca_knn.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n✓ Results saved to results_pca_knn.json")
