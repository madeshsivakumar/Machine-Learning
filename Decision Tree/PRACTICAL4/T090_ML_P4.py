import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv("Iris.csv")

feats = list(df.columns[1:-1])
X = df[feats]
y = df["Species"]

y.value_counts().plot.bar(color=["#5cb85c", "#d9534f", "#337ab7"], rot=0)
plt.title("Step 1: Class balance")
plt.show()

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

fig, ax = plt.subplots(1, 2, figsize=(12, 5))

df[feats].nunique().sort_values().plot.barh(ax=ax[0])
ax[0].set_title("Step 2: Unique values per feature")

pd.DataFrame({
    "train": ytr.value_counts(normalize=True),
    "test": yte.value_counts(normalize=True)
}).plot.bar(ax=ax[1], rot=0)

ax[1].set_title("Step 3: Train/test class share")
plt.tight_layout()
plt.show()

def entropy(s):
    p = s.value_counts(normalize=True)
    return -(p * np.log2(p)).sum()

p = np.linspace(0.001, 0.999, 200)

plt.plot(p, -(p * np.log2(p) + (1-p) * np.log2(1-p)), "k")
plt.scatter((ytr == "Iris-setosa").mean(), entropy(ytr),
            c="r", label=f"Our data H = {entropy(ytr):.3f}")

plt.title("Step 4: Entropy of the parent node")
plt.xlabel("Share of Iris-setosa")
plt.legend()
plt.show()

def best_information_gain(x, y):
    data = pd.DataFrame({"x": x, "y": y}).sort_values("x")
    values = data["x"].to_numpy()
    parent_entropy = entropy(y)
    best_gain = 0

    for i in range(1, len(values)):
        if values[i] == values[i-1]:
            continue

        threshold = (values[i] + values[i-1]) / 2

        left = data[data["x"] <= threshold]["y"]
        right = data[data["x"] > threshold]["y"]

        gain = parent_entropy - (
            len(left) / len(data) * entropy(left) +
            len(right) / len(data) * entropy(right)
        )

        best_gain = max(best_gain, gain)

    return best_gain

ig = pd.Series({
    c: best_information_gain(Xtr[c], ytr)
    for c in feats
}).sort_values(ascending=False)

top = ig.index[0]

fig, ax = plt.subplots(1, 2, figsize=(13, 5))

ig.sort_values().plot.barh(ax=ax[0], color="#d9534f")
ax[0].set_title("Step 5: Information gain per feature")

groups = pd.cut(Xtr[top], bins=2, labels=["Low", "High"])

pd.crosstab(groups, ytr, normalize="index").plot.bar(
    stacked=True, ax=ax[1]
)

ax[1].set_title(f"Step 6: Groups made by '{top}'")
plt.tight_layout()
plt.show()

clf = DecisionTreeClassifier(
    criterion="entropy", random_state=42
).fit(Xtr, ytr)

plt.figure(figsize=(16, 8))
plot_tree(
    clf,
    max_depth=3,
    feature_names=X.columns,
    class_names=clf.classes_,
    filled=True
)

plt.title("Step 7: Decision Tree")
plt.show()

t = clf.tree_
l, r = t.children_left[0], t.children_right[0]
n, H = t.n_node_samples, t.impurity

print(
    X.columns[t.feature[0]],
    "| Information gain =",
    round(H[0] - n[l]/n[0]*H[l] - n[r]/n[0]*H[r], 4)
)

accs = [
    accuracy_score(
        yte,
        DecisionTreeClassifier(
            criterion="entropy",
            max_depth=d,
            random_state=42
        ).fit(Xtr, ytr).predict(Xte)
    )
    for d in range(1, 9)
]

fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))

ax[0].plot(range(1, 9), accs, marker="o")
ax[0].set_title("Step 8: Accuracy vs depth")

ConfusionMatrixDisplay.from_estimator(
    clf, Xte, yte, cmap="Blues", colorbar=False, ax=ax[1]
)
ax[1].set_title("Step 9: Confusion matrix")

pd.Series(clf.feature_importances_, X.columns).nlargest(4)[::-1].plot.barh(ax=ax[2])
ax[2].set_title("Step 10: Feature importance")

plt.tight_layout()
plt.show()

print("Test accuracy:", accuracy_score(yte, clf.predict(Xte)))
