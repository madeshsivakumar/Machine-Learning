import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv("heart.csv")

df["target"].value_counts().sort_index().plot.bar(
    color=["#d9534f", "#5cb85c"], rot=0
)

plt.title(f"Step 1: Target balance ({len(df)} patients)")
plt.xlabel("target")
plt.show()

print("Missing values:", df.isna().sum().sum(),
      "| Duplicate rows:", df.duplicated().sum())

df.corr()["target"].drop("target").sort_values().plot.barh(
    color="#337ab7"
)

plt.title("Step 2: Correlation of each feature with target")
plt.tight_layout()
plt.show()

p = np.linspace(0.001, 0.999, 200)

plt.plot(p, 2 * p * (1-p), label="Gini = 1 - sum(p²)")
plt.plot(
    p,
    -(p * np.log2(p) + (1-p) * np.log2(1-p)),
    label="Entropy"
)

plt.title("Step 3: Gini vs Entropy (both peak at 50/50)")
plt.xlabel("Share of class 1")
plt.ylabel("Impurity")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

X, y = df.drop(columns="target"), df["target"]

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

mk = lambda c, d: DecisionTreeClassifier(
    criterion=c, max_depth=d, random_state=42
)

depths = range(1, 11)
best = {}

for c in ["gini", "entropy"]:
    cv = [
        cross_val_score(mk(c, d), Xtr, ytr, cv=5).mean()
        for d in depths
    ]

    best[c] = list(depths)[int(np.argmax(cv))]

    plt.plot(
        depths, cv, marker="o",
        label=f"{c} (best depth {best[c]})"
    )

plt.title("Step 4: 5-fold CV accuracy vs depth")
plt.xlabel("Tree depth")
plt.ylabel("CV accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

clf = {
    c: mk(c, best[c]).fit(Xtr, ytr)
    for c in best
}

fig, ax = plt.subplots(1, 2, figsize=(18, 8))

for a, c in zip(ax, clf):
    plot_tree(
        clf[c],
        max_depth=3,
        feature_names=X.columns,
        filled=True,
        ax=a
    )
    a.set_title(f"Step 5: {c} tree")

plt.show()

fig, ax = plt.subplots(2, 2, figsize=(11, 9))

for j, c in enumerate(clf):
    ConfusionMatrixDisplay.from_estimator(
        clf[c], Xte, yte,
        cmap="Blues",
        colorbar=False,
        ax=ax[0, j]
    )

    ax[0, j].set_title(f"Step 6: {c} confusion matrix")

    pd.Series(
        clf[c].feature_importances_,
        X.columns
    ).sort_values().tail(6).plot.barh(ax=ax[1, j])

    ax[1, j].set_title(f"Step 7: {c} feature importance")

    print(
        c,
        "| depth", best[c],
        "| root feature:", X.columns[clf[c].tree_.feature[0]],
        "| test accuracy:",
        round(accuracy_score(yte, clf[c].predict(Xte)), 4)
    )

plt.tight_layout()
plt.show()
