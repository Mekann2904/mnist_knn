# mnist_pca_knn.py
# pip install scikit-learn numpy

from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import numpy as np
import time

# 1) データ取得（70,000枚：公式分割相当 60,000/10,000）
X, y = fetch_openml("mnist_784", version=1, return_X_y=True, as_frame=False)
X = (X.astype(np.float32)) / 255.0
y = y.astype(np.uint8)

X_train, y_train = X[:60000], y[:60000]
X_test,  y_test  = X[60000:], y[60000:]

# 2) PCA→kNN パイプライン
#   - n_components は用途に応じて変更（例：64/100/0.95）
#   - whiten はTrueで各主成分を分散1に正規化（kNNで効くことがある）
pca_components = 64      # 例: 64次元
use_whiten = False       # 必要に応じて True を試す

clf = Pipeline([
    ("pca", PCA(n_components=pca_components, whiten=use_whiten, random_state=0)),
    ("knn", KNeighborsClassifier(n_neighbors=3, weights="distance", metric="euclidean", n_jobs=-1)),
])

# 3) 学習と評価（簡単な計時）
t0 = time.time()
clf.fit(X_train, y_train)
fit_sec = time.time() - t0

t0 = time.time()
pred = clf.predict(X_test)
pred_sec = time.time() - t0

acc = accuracy_score(y_test, pred)

# 4) 情報表示
pca = clf.named_steps["pca"]
if hasattr(pca, "explained_variance_ratio_"):
    cumvar = float(np.cumsum(pca.explained_variance_ratio_)[-1])
    n_comp_eff = getattr(pca, "n_components_", pca_components)
else:
    cumvar = float("nan")
    n_comp_eff = pca_components

print(f"Effective n_components: {n_comp_eff}")
print(f"Cumulative explained variance: {cumvar*100:.2f}%")
print(f"Test accuracy: {acc*100:.2f}%")
print(f"Fit time (incl. PCA): {fit_sec:.2f}s")
print(f"Predict time: {pred_sec:.2f}s")

