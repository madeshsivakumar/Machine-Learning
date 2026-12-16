import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.inspection import DecisionBoundaryDisplay

d = pd.read_csv("Iris.csv").drop(columns="Id")
X, y = d.drop(columns="Species"), pd.factorize(d["Species"])[0]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

ks = list(range(1, 51))
tr, te = [], []
for k in ks:
    m = KNeighborsClassifier(n_neighbors=k).fit(Xtr, ytr)
    tr.append(m.score(Xtr, ytr)); te.append(m.score(Xte, yte))
for k, label in [(1, "High variance"), (30, "High bias")]:
    print(f"K={k:2} ({label}) | Train={tr[k-1]:.3f} | Test={te[k-1]:.3f}")

plt.plot(ks, tr, label="Train"); plt.plot(ks, te, label="Test")
plt.axvline(1, color="r", linestyle="--", label="K=1 (high variance)")
plt.axvline(30, color="g", linestyle="--", label="K=30 (high bias)")
plt.xlabel("K (neighbors)"); plt.ylabel("Accuracy")
plt.title("Bias-Variance Tradeoff"); plt.legend(); plt.show()

x = np.arange(2)
plt.bar(x - 0.2, [tr[0], tr[29]], 0.4, label="Train"); plt.bar(x + 0.2, [te[0], te[29]], 0.4, label="Test")
plt.xticks(x, ["K=1", "K=30"]); plt.ylabel("Accuracy"); plt.ylim(0.5, 1.05)
plt.title("K=1 vs K=30"); plt.legend(); plt.show()

cols = ["PetalLengthCm", "PetalWidthCm"]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for a, k in zip(ax, [1, 30]):
    m = KNeighborsClassifier(n_neighbors=k).fit(X[cols], y)
    DecisionBoundaryDisplay.from_estimator(m, X[cols], ax=a, alpha=0.4, response_method="predict")
    a.scatter(X[cols[0]], X[cols[1]], c=y, edgecolor="k")
    a.set_title(f"K={k}")
plt.tight_layout(); plt.show()
