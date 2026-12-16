import pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay

df = pd.read_csv("data.csv")
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
df["target"] = (df["diagnosis"] == "B").astype(int)
X, y = df.drop(columns=["diagnosis", "target"]), df["target"]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)).fit(Xtr, ytr)
pred, prob = knn.predict(Xte), knn.predict_proba(Xte)[:, 1]
print("Accuracy :", accuracy_score(yte, pred))
print("Precision:", precision_score(yte, pred))
print("Recall :", recall_score(yte, pred))
print("F1-score :", f1_score(yte, pred))
print("ROC-AUC :", roc_auc_score(yte, prob))

cv = cross_val_score(knn, X, y, cv=5)
print("5-fold CV scores:", cv.round(3), "| Mean:", cv.mean().round(3))

fpr, tpr, _ = roc_curve(yte, prob)
plt.plot(fpr, tpr, label=f"KNN (AUC = {roc_auc_score(yte, prob):.3f})")
plt.plot([0, 1], [0, 1], "--", label="Random")
plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate (Recall)")
plt.title("ROC Curve"); plt.legend(); plt.show()

ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["Malignant", "Benign"])
plt.title("Confusion Matrix"); plt.show()

plt.bar(range(1, 6), cv)
plt.axhline(cv.mean(), color="r", linestyle="--", label=f"Mean = {cv.mean():.3f}")
plt.xlabel("Fold"); plt.ylabel("Accuracy"); plt.ylim(0.8, 1.0)
plt.title("5-Fold Cross-Validation"); plt.legend(); plt.show()
