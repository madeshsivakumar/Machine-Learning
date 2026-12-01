import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
iris = pd.read_csv("Iris.csv")
iris = iris.drop("Id", axis=1)

X = iris.drop("Species", axis=1)
y = iris["Species"]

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
for i, species in enumerate(le.classes_):
    plt.scatter(
        X_train.iloc[:, 2][y_train == i],
        X_train.iloc[:, 3][y_train == i],
        label=species
    )
plt.title("Before KNN: Iris Training Data")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend()
plt.grid()
plt.show()

# 5. Manual Euclidean Distance Calculation
print("\nManual Euclidean Distances (First 5 Test Samples)")

for i in range(5):
    distances = np.sqrt(np.sum((X_train_scaled - X_test_scaled[i]) ** 2, axis=1))
    nearest_indices = np.argsort(distances)[:3]

    print("\nTest Sample:", i + 1)
    print("Top 3 Distances:", distances[nearest_indices])
    print("Predicted Species:", le.inverse_transform(
        [np.bincount(y_train[nearest_indices]).argmax()]
    )[0])
    print("Actual Species:", le.inverse_transform([y_test[i]])[0])

# 6. Plot Manual Distances
plt.figure(figsize=(8, 5))

for i in range(5):
    distances = np.sqrt(np.sum((X_train_scaled - X_test_scaled[i]) ** 2, axis=1))
    nearest_indices = np.argsort(distances)[:3]
    plt.bar(
        np.arange(3) + i * 0.15,
        distances[nearest_indices],
        width=0.15,
        label="Sample " + str(i + 1)
    )

plt.title("Manual Euclidean Distances (First 5 Test Samples)")
plt.xlabel("Nearest Neighbours")
plt.ylabel("Euclidean Distance")
plt.legend()
plt.show()

# 7. KNN Accuracy Comparison
k_values = [3, 5, 7]
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    accuracies.append(accuracy)

    print("\nK =", k)
    print("Accuracy:", round(accuracy * 100, 2), "%")

# 8. Accuracy Comparison Graph
plt.figure(figsize=(8, 5))
plt.bar(k_values, accuracies, width=1.5)
plt.title("KNN Accuracy Comparison (Euclidean Distance)")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Accuracy")
plt.xticks(k_values)
plt.ylim(0, 1.1)

for i, acc in enumerate(accuracies):
    plt.text(k_values[i], acc + 0.02, str(round(acc * 100, 2)) + "%", ha="center")

plt.show()

# 9. Decision Boundary using Petal Features (K=5)
X_petal = iris[["PetalLengthCm", "PetalWidthCm"]]

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(
    X_petal, y, test_size=0.2, random_state=42, stratify=y
)

scaler_p = StandardScaler()
X_train_p = scaler_p.fit_transform(X_train_p)
X_test_p = scaler_p.transform(X_test_p)

knn_p = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn_p.fit(X_train_p, y_train_p)

x_min, x_max = X_train_p[:, 0].min() - 1, X_train_p[:, 0].max() + 1
y_min, y_max = X_train_p[:, 1].min() - 1, X_train_p[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = knn_p.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(8, 5))
plt.contourf(xx, yy, Z, alpha=0.3)

for i, species in enumerate(le.classes_):
    plt.scatter(
        X_train_p[y_train_p == i, 0],
        X_train_p[y_train_p == i, 1],
        label=species
    )

plt.title("After KNN (K=5): Decision Boundaries")
plt.xlabel("Scaled Petal Length")
plt.ylabel("Scaled Petal Width")
plt.legend()
plt.show()

# 10. Confusion Matrix and Classification Report
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix (KNN, K=5)")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.xticks(range(3), le.classes_, rotation=20)
plt.yticks(range(3), le.classes_)

for i in range(3):
    for j in range(3):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.colorbar()
plt.show()

print("\nClassification Report (K=5)")
print(classification_report(y_test, y_pred, target_names=le.classes_))
