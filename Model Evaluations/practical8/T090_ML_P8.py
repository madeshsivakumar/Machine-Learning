import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier

t = pd.read_csv("train.csv")
t["Age"] = t["Age"].fillna(t["Age"].median())
t["Embarked"] = t["Embarked"].fillna(t["Embarked"].mode()[0])
X = pd.get_dummies(t[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]], drop_first=True)
y = t["Survived"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

depths = list(range(1, 16))
train_acc, test_acc, cv_acc = [], [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    cv_acc.append(cross_val_score(m, Xtr, ytr, cv=5).mean())
    m.fit(Xtr, ytr)
    train_acc.append(m.score(Xtr, ytr)); test_acc.append(m.score(Xte, yte))

best = depths[int(np.argmax(cv_acc))]
names, tr3, te3 = [], [], []
for d, label in [(1, "Underfit"), (10, "Overfit"), (best, "Optimal")]:
    i = depths.index(d)
    print(f"{label:9} max_depth={d:2} | Train={train_acc[i]:.3f} | Test={test_acc[i]:.3f}")
    names.append(f"{label}\n(depth {d})"); tr3.append(train_acc[i]); te3.append(test_acc[i])

plt.plot(depths, train_acc, marker="o", label="Train")
plt.plot(depths, test_acc, marker="o", label="Test")
plt.axvline(best, color="g", linestyle="--", label=f"Optimal depth = {best}")
plt.xlabel("max_depth"); plt.ylabel("Accuracy")
plt.title("Train vs Test Accuracy"); plt.legend(); plt.show()

plt.plot(depths, cv_acc, marker="o", color="purple")
plt.axvline(best, color="g", linestyle="--")
plt.xlabel("max_depth"); plt.ylabel("CV Accuracy (5-fold)")
plt.title("Cross-Validation to Find Optimal Depth"); plt.show()

x = np.arange(3)
plt.bar(x - 0.2, tr3, 0.4, label="Train"); plt.bar(x + 0.2, te3, 0.4, label="Test")
plt.xticks(x, names); plt.ylabel("Accuracy"); plt.ylim(0.5, 1.0)
plt.title("Underfit vs Overfit vs Optimal"); plt.legend(); plt.show()
