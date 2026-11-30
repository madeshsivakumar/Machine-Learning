import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

df = pd.read_csv("diabetes.csv")

print("First 5 Rows of Dataset:")
print(df.head())
print("\nDataset Shape:", df.shape)

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

target_names = ["Non-Diabetic", "Diabetic"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

plt.figure(figsize=(8, 5))

for label, name in enumerate(target_names):
    mask = y_train == label
    plt.scatter(
        X_train["Glucose"].values[mask],
        X_train["BMI"].values[mask],
        label=name,
        alpha=0.7
    )

plt.title("Before KNN: Raw Diabetes Training Data")
plt.xlabel("Glucose")
plt.ylabel("BMI")
plt.legend()
plt.grid(True)
plt.show()

k = 5

metrics = {
    "Euclidean": {"metric": "euclidean"},
    "Manhattan": {"metric": "manhattan"},
    "Minkowski (p=3)": {"metric": "minkowski", "p": 3},
    "Chebyshev": {"metric": "chebyshev"},
    "Cosine": {"metric": "cosine"}
}

results = {}
models = {}

print("\nKNN Accuracy Comparison for K = 5")

for name, params in metrics.items():

    knn = KNeighborsClassifier(
        n_neighbors=k,
        algorithm="brute",
        **params
    )

    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred) * 100

    results[name] = accuracy
    models[name] = knn

    print("\nDistance Metric:", name)
    print("Accuracy:", round(accuracy, 2), "%")

plt.figure(figsize=(9, 5))

bars = plt.bar(
    results.keys(),
    results.values(),
    color=["blue", "green", "purple", "gold", "skyblue"]
)

plt.title("KNN Test Accuracy Across Different Distance Metrics (K=5)")
plt.xlabel("Distance Metrics")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20)
plt.grid(axis="y", alpha=0.3)

for bar, accuracy in zip(bars, results.values()):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{accuracy:.2f}%",
        ha="center",
        va="bottom"
    )

plt.tight_layout()
plt.show()

k_values = [1, 3, 5, 7, 9, 11, 13, 15]

metric_accuracies = {}

for name, params in metrics.items():

    scores = []

    for n in k_values:

        knn = KNeighborsClassifier(
            n_neighbors=n,
            algorithm="brute",
            **params
        )

        knn.fit(X_train_scaled, y_train)
        pred = knn.predict(X_test_scaled)

        scores.append(accuracy_score(y_test, pred) * 100)

    metric_accuracies[name] = scores

plt.figure(figsize=(9, 6))

for name, scores in metric_accuracies.items():
    plt.plot(
        k_values,
        scores,
        marker="o",
        label=name
    )

plt.title("KNN Accuracy vs K Value by Distance Metric")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(k_values)
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

best_metric = max(results, key=results.get)
best_accuracy = results[best_metric]

print("\nBest Distance Metric:", best_metric)
print("Best Accuracy:", round(best_accuracy, 2), "%")

best_knn = models[best_metric]
y_pred = best_knn.predict(X_test_scaled)

print("\nClassification Report")

print(classification_report(
    y_test,
    y_pred,
    target_names=target_names
))

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=target_names
)

fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, cmap="Blues")
plt.title("Confusion Matrix (KNN, K=5)")
plt.tight_layout()
plt.show()

X_2d = df[["Glucose", "BMI"]].values

X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
    X_2d, y, test_size=0.2, random_state=42, stratify=y
)

scaler_2d = StandardScaler()

X_train_2d = scaler_2d.fit_transform(X_train_2d)
X_test_2d = scaler_2d.transform(X_test_2d)

knn_2d = KNeighborsClassifier(
    n_neighbors=5,
    algorithm="brute",
    **metrics[best_metric]
)

knn_2d.fit(X_train_2d, y_train_2d)

x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 200),
    np.linspace(y_min, y_max, 200)
)

Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(9, 6))

plt.contourf(xx, yy, Z, alpha=0.3, cmap="Pastel1")

for label, name in enumerate(target_names):
    mask = y_test_2d == label

    plt.scatter(
        X_test_2d[mask, 0],
        X_test_2d[mask, 1],
        label=name,
        edgecolors="black",
        s=30
    )

plt.title("After KNN: Diabetes Decision Boundaries")
plt.xlabel("Scaled Glucose")
plt.ylabel("Scaled BMI")
plt.legend()
plt.show()
