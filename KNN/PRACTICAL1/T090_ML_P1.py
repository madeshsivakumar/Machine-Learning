import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

df = pd.read_csv("Dry Beans Dataset.csv")

print("First 5 Rows of Dataset:")
print(df.head())
print("\nDataset Shape:", df.shape)

X = df.drop("Class", axis=1)
y = df["Class"]

le = LabelEncoder()
y = le.fit_transform(y)
target_names = le.classes_

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

plt.figure(figsize=(8, 5))
for i, name in enumerate(target_names):
    mask = y_train == i
    plt.scatter(
        X_train["Area"].values[mask],
        X_train["Perimeter"].values[mask],
        label=name,
        alpha=0.5
    )
plt.title("Before KNN: Dry Beans Training Data")
plt.xlabel("Area")
plt.ylabel("Perimeter")
plt.legend()
plt.grid(True)
plt.show()

print("\nManual Euclidean Distances for First 5 Test Samples")

for i in range(5):
    test_sample = X_test_scaled[i]
    distances = np.sqrt(
        np.sum((X_train_scaled - test_sample) ** 2, axis=1)
    )
    nearest_indices = np.argsort(distances)[:3]

    print("\nTest Sample:", i + 1)
    print("Actual Class:", le.inverse_transform([y_test[i]])[0])

    for j, index in enumerate(nearest_indices):
        print(
            j + 1, "Nearest Distance:",
            round(distances[index], 4),
            "Class:",
            le.inverse_transform([y_train[index]])[0]
        )

    knn_manual = KNeighborsClassifier(n_neighbors=3)
    knn_manual.fit(X_train_scaled, y_train)
    prediction = knn_manual.predict(test_sample.reshape(1, -1))
    print("Predicted Class:", le.inverse_transform(prediction)[0])

k_values = [3, 5, 7]
accuracies = []

print("\nKNN Accuracy Comparison")

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred) * 100
    accuracies.append(accuracy)
    print("\nK =", k)
    print("Accuracy:", round(accuracy, 2), "%")

plt.figure(figsize=(7, 5))
bars = plt.bar([str(k) for k in k_values], accuracies)
plt.title("KNN Accuracy Comparison (Euclidean Distance)")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)

for bar, accuracy in zip(bars, accuracies):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{accuracy:.2f}%",
        ha="center",
        va="bottom"
    )

plt.show()

best_index = np.argmax(accuracies)
best_k = k_values[best_index]

print("\nBest K Value:", best_k)
print("Best Accuracy:", round(accuracies[best_index], 2), "%")

knn = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

print("\nClassification Report")
print(classification_report(y_test, y_pred, target_names=target_names))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=target_names
)
fig, ax = plt.subplots(figsize=(9, 7))
disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
plt.title("Confusion Matrix (KNN)")
plt.tight_layout()
plt.show()

X_2d = df[["Area", "Perimeter"]].values
X_train_2d, X_test_2d, y_train_2d, y_test_2d = train_test_split(
    X_2d, y, test_size=0.2, random_state=42, stratify=y
)
scaler_2d = StandardScaler()
X_train_2d = scaler_2d.fit_transform(X_train_2d)
X_test_2d = scaler_2d.transform(X_test_2d)

knn_2d = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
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
for i, name in enumerate(target_names):
    mask = y_test_2d == i
    plt.scatter(
        X_test_2d[mask, 0],
        X_test_2d[mask, 1],
        label=name,
        edgecolors="black",
        s=25
    )
plt.title("After KNN: Decision Boundaries and Test Classification")
plt.xlabel("Scaled Area")
plt.ylabel("Scaled Perimeter")
plt.legend()
plt.show()
