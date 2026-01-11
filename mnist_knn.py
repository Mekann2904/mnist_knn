# mnist_knn.py
# pip install scikit-learn numpy

from sklearn.datasets import fetch_openml
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
import numpy as np

# 1) データ取得（70,000枚：28x28=784次元）
#   - OpenMLのMNISTは順序が「先頭6万=学習、後ろ1万=テスト」に対応している
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = (X.astype(np.float32)) / 255.0
y = y.astype(np.uint8)

X_train, y_train = X[:60000], y[:60000]
X_test,  y_test  = X[60000:], y[60000:]

# 2) 最近傍法（KNN）
#   - k=3、距離重みあり（遠い近傍の影響を減らす）
#   - brute force だが n_jobs=-1 で並列化
knn = KNeighborsClassifier(
    n_neighbors=3,
    weights="distance",
    metric="euclidean",
    n_jobs=-1,
)
knn.fit(X_train, y_train)

# 3) 評価
pred = knn.predict(X_test)
acc = accuracy_score(y_test, pred)
print(f"Test accuracy: {acc*100:.2f}%")

