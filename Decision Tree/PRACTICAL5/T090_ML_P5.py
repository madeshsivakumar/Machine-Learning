import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, ConfusionMatrixDisplay

df = pd.read_csv("titanic3.csv")

df["survived"].map({0: "died", 1: "survived"}).value_counts().plot.bar(
    color=["#d9534f", "#5cb85c"], rot=0
)

plt.title(f"Step 1: Survival balance ({len(df)} passengers)")
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

miss = df.isna().sum()
miss[miss > 0].plot.bar(ax=ax[0], color="#f0ad4e")
ax[0].set_title("Step 2a: Missing values per column")

df.groupby(df["boat"].notna())["survived"].mean().rename({
    False: "no lifeboat listed",
    True: "lifeboat listed"
}).plot.bar(ax=ax[1], rot=0, color="#d9534f")

ax[1].set_title("Step 2b: 'boat' gives away the answer (leakage)")
ax[1].set_ylabel("Survival rate")

plt.tight_layout()
plt.show()

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

df["age"].plot.hist(bins=20, ax=ax[0])
ax[0].set_title(f"Step 3a: Age before filling ({df['age'].isna().sum()} missing)")

df = df.drop(columns=["name", "ticket", "cabin", "boat", "body", "home.dest"])

df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

df["age"].plot.hist(bins=20, ax=ax[1], color="green")
ax[1].set_title("Step 3b: Age after filling with median")

plt.tight_layout()
plt.show()

df["sex"] = df["sex"].map({"male": 0, "female": 1})
df = pd.get_dummies(df, columns=["embarked"], dtype=int)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

df.groupby("sex")["survived"].mean().rename({
    0: "male", 1: "female"
}).plot.bar(ax=ax[0], rot=0, color=["#337ab7", "#d9534f"])

ax[0].set_title("Step 4a: Survival rate by sex")

df.groupby("pclass")["survived"].mean().plot.bar(ax=ax[1], rot=0)
ax[1].set_title("Step 4b: Survival rate by class")

plt.tight_layout()
plt.show()

X, y = df.drop(columns="survived"), df["survived"]

Xtr, Xte, ytr, yte = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

depths = range(1, 11)

mk = lambda d: DecisionTreeClassifier(
    criterion="entropy", max_depth=d, random_state=42
)

tr = [mk(d).fit(Xtr, ytr).score(Xtr, ytr) for d in depths]

cv = [
    cross_val_score(mk(d), Xtr, ytr, cv=5).mean()
    for d in depths
]

bd = list(depths)[int(np.argmax(cv))]

plt.plot(depths, tr, marker="o", label="train")
plt.plot(depths, cv, marker="o", label="5-fold CV")
plt.axvline(bd, ls="--", c="gray")

plt.title(f"Step 5: Overfitting check (best depth = {bd})")
plt.xlabel("Tree depth")
plt.ylabel("Accuracy")
plt.legend()
plt.show()

clf = mk(bd).fit(Xtr, ytr)

plt.figure(figsize=(16, 8))

plot_tree(
    clf,
    feature_names=X.columns,
    class_names=["died", "survived"],
    filled=True
)

plt.title("Step 6: The tree")
plt.show()

t = clf.tree_
l, r = t.children_left[0], t.children_right[0]
n, H = t.n_node_samples, t.impurity

print(
    X.columns[t.feature[0]],
    "| Information gain of root split =",
    round(H[0] - n[l] / n[0] * H[l] - n[r] / n[0] * H[r], 4)
)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))

ConfusionMatrixDisplay.from_estimator(
    clf, Xte, yte,
    display_labels=["died", "survived"],
    cmap="Blues",
    colorbar=False,
    ax=ax[0]
)

ax[0].set_title("Step 7: Confusion matrix")

pd.Series(
    clf.feature_importances_,
    X.columns
).sort_values().tail(6).plot.barh(ax=ax[1])

ax[1].set_title("Step 8: Feature importance")

plt.tight_layout()
plt.show()

print("Test accuracy:", round(accuracy_score(yte, clf.predict(Xte)), 4))
