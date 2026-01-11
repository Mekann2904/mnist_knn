# mnist_knn_eval.py
# pip install scikit-learn numpy psutil matplotlib

import time
import psutil
import os
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import json


def get_memory_usage():
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)


print("=" * 60)
print("KNN Evaluation on MNIST Dataset")
print("=" * 60)

# Initial memory
mem_before = get_memory_usage()

# 1) データ取得
print("\n[1/5] Loading MNIST dataset...")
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
print(f"  - Features: {X_train.shape[1]} (28x28 pixels)")
print(f"  - Data load time: {data_load_time:.2f}s")
print(f"  - Memory after data loading: {mem_after_data:.2f} MB")

# 2) KNN学習
print("\n[2/5] Training KNN (k=3, weighted)...")
t0 = time.time()
knn = KNeighborsClassifier(
    n_neighbors=3,
    weights="distance",
    metric="euclidean",
    n_jobs=-1,
)
knn.fit(X_train, y_train)
train_time = time.time() - t0
mem_after_train = get_memory_usage()

print(f"  - Training time: {train_time:.2f}s")
print(f"  - Memory after training: {mem_after_train:.2f} MB")
print(f"  - Memory increase: {mem_after_train - mem_after_data:.2f} MB")

# 3) 推論
print("\n[3/5] Running inference...")
t0 = time.time()
pred = knn.predict(X_test)
predict_time = time.time() - t0
mem_after_pred = get_memory_usage()

print(f"  - Prediction time: {predict_time:.2f}s")
print(f"  - Average time per sample: {predict_time * 1000 / len(X_test):.2f} ms")
print(f"  - Memory after prediction: {mem_after_pred:.2f} MB")

# 4) 評価
print("\n[4/5] Computing metrics...")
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

# 5) 詳細レポート
print("\n[5/5] Detailed classification report:")
print(classification_report(y_test, pred, digits=4))

# まとめ
print("\n" + "=" * 60)
print("Summary")
print("=" * 60)
summary = {
    "dataset": "MNIST",
    "train_samples": 60000,
    "test_samples": 10000,
    "features": 784,
    "model": "KNN (k=3, weighted)",
    "test_accuracy": f"{acc * 100:.2f}%",
    "data_load_time_sec": f"{data_load_time:.2f}",
    "train_time_sec": f"{train_time:.2f}",
    "predict_time_sec": f"{predict_time:.2f}",
    "predict_time_per_sample_ms": f"{predict_time * 1000 / len(X_test):.2f}",
    "memory_usage_mb": f"{mem_after_pred:.2f}",
}

for key, value in summary.items():
    print(f"{key}: {value}")

# 結果をJSONで保存
with open("results_knn.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n✓ Results saved to results_knn.json")
