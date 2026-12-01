import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
cancer = pd.read_csv("data.csv")
cancer = cancer.drop(["id", "Unnamed: 32"], axis=1, errors="ignore")

X = cancer.drop("diagnosis", axis=1)
y = cancer["diagnosis"]

le = LabelEncoder()
y = le.fit_transform(y)

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Visualize Training Data
plt.figure(figsize=(8, 5))

for i, label in enumerate(le.classes_):
    plt.scatter(
        X_train.iloc[:, 0][y_train == i],
        X_train.iloc[:, 1][y_train == i],
        label=label
    )

plt.title("Before KNN: Raw Tumour Data")
plt.xlabel("Mean Radius")
plt.ylabel("Mean Texture")
plt.legend(title="Diagnosis")
plt.show()

# 5. Compare Different Distance Metrics
metrics = {
    "Euclidean": ("euclidean", {}),
    "Manhattan": ("manhattan", {}),
    "Minkowski (p=3)": ("minkowski", {"p": 3}),
    "Chebyshev": ("chebyshev", {}),
    "Cosine": ("cosine", {})
}

results = {}

for name, (metric, params) in metrics.items():
    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric=metric,
        **params
    )

    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred) * 100
    results[name] = acc

    print("\nDistance Metric:", name)
    print("Accuracy:", round(acc, 2), "%")

# 6. Plot Accuracy Comparison
plt.figure(figsize=(9, 5))
plt.bar(results.keys(), results.values())
plt.title("KNN Test Accuracy Across Different Distance Metrics (K=5)")
plt.xlabel("Distance Metric")
plt.ylabel("Test Accuracy (%)")
plt.ylim(80, 100)
plt.xticks(rotation=15)

for i, value in enumerate(results.values()):
    plt.text(i, value + 0.2, str(round(value, 2)) + "%", ha="center")

plt.show()

# 7. KNN Accuracy vs K Value by Distance Metric
k_range = [1, 3, 5, 7, 9, 11, 13, 15]
k_results = {}

for name, (metric, params) in metrics.items():
    accuracies = []

    for k in k_range:
        knn = KNeighborsClassifier(
            n_neighbors=k,
            metric=metric,
            **params
        )

        knn.fit(X_train_scaled, y_train)
        y_pred = knn.predict(X_test_scaled)

        acc = accuracy_score(y_test, y_pred) * 100
        accuracies.append(acc)

    k_results[name] = accuracies

plt.figure(figsize=(9, 5))

for name, accuracies in k_results.items():
    plt.plot(k_range, accuracies, marker="o", label=name)

plt.title("KNN Accuracy vs K Value by Distance Metric")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(k_range)
plt.legend()
plt.grid()
plt.show()

# 8. Find Best Distance Metric
best_metric = max(results, key=results.get)
print("\nBest Distance Metric:", best_metric)
print("Best Accuracy:", round(results[best_metric], 2), "%")

# 9. Decision Boundary using Mean Radius and Mean Texture
X_2 = cancer[["radius_mean", "texture_mean"]]

X_train_2, X_test_2, y_train_2, y_test_2 = train_test_split(
    X_2, y, test_size=0.2, random_state=42, stratify=y
)

scaler_2 = StandardScaler()
X_train_2 = scaler_2.fit_transform(X_train_2)
X_test_2 = scaler_2.transform(X_test_2)

knn_2 = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
knn_2.fit(X_train_2, y_train_2)

x_min, x_max = X_train_2[:, 0].min() - 1, X_train_2[:, 0].max() + 1
y_min, y_max = X_train_2[:, 1].min() - 1, X_train_2[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.05),
    np.arange(y_min, y_max, 0.05)
)

Z = knn_2.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.3)

for i, label in enumerate(le.classes_):
    plt.scatter(
        X_train_2[y_train_2 == i, 0],
        X_train_2[y_train_2 == i, 1],
        label=label
    )

plt.title("After KNN (K=5, Manhattan): Tumour Decision Boundaries")
plt.xlabel("Scaled Mean Radius")
plt.ylabel("Scaled Mean Texture")
plt.legend(title="Diagnosis")
plt.show()

# 10. Confusion Matrix using K=5 Manhattan Distance
knn = KNeighborsClassifier(n_neighbors=5, metric="manhattan")
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

print("\nClassification Report (K=5, Manhattan)")
print(classification_report(y_test, y_pred, target_names=le.classes_))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
plt.imshow(cm, cmap="Reds")
plt.title("Confusion Matrix (KNN, K=5, Manhattan Distance)")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.xticks(range(2), le.classes_)
plt.yticks(range(2), le.classes_)

for i in range(2):
    for j in range(2):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.show()
