import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("mnist_test.csv")

print("First 5 Rows of Dataset:")
print(df.iloc[:, :10].head())
print("\nDataset Shape:", df.shape)

X = df.drop("label", axis=1).values
y = df["label"].values

X = X.astype("float32") / 255.0

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train = X_train[:5000]
y_train = y_train[:5000]

print("\nTraining Samples:", X_train.shape[0])
print("Testing Samples:", X_test.shape[0])

plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].reshape(28, 28), cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")

plt.suptitle("Before KNN: Raw Handwritten Digit Samples (Training Set)")
plt.tight_layout()
plt.show()

k_values = [1, 3, 5, 7, 9, 11]
accuracies = []

print("\nKNN Accuracy Comparison")

for k in k_values:
    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric="euclidean",
        algorithm="brute",
        n_jobs=-1
    )
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred) * 100
    accuracies.append(accuracy)
    print("\nK =", k)
    print("Accuracy:", round(accuracy, 2), "%")

plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker="o", color="blue")
plt.title("KNN Handwritten Digit Recognition: Accuracy vs K")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(k_values)
plt.grid(True)

for k, acc in zip(k_values, accuracies):
    plt.text(k, acc, f"{acc:.2f}%", ha="center", va="bottom")

plt.show()

best_index = np.argmax(accuracies)
best_k = k_values[best_index]

print("\nBest K Value:", best_k)
print("Best Accuracy:", round(accuracies[best_index], 2), "%")

knn = KNeighborsClassifier(
    n_neighbors=best_k,
    metric="euclidean",
    algorithm="brute",
    n_jobs=-1
)

knn.fit(X_train, y_train)

test_images = X_test[:3]
actual_labels = y_test[:3]

distances, indices = knn.kneighbors(test_images, n_neighbors=5)

plt.figure(figsize=(12, 7))

for i in range(3):
    plt.subplot(3, 6, i * 6 + 1)
    plt.imshow(test_images[i].reshape(28, 28), cmap="gray")
    plt.title("Test Image\nActual: " + str(actual_labels[i]))
    plt.axis("off")

    for j in range(5):
        neighbour = X_train[indices[i][j]]
        neighbour_label = y_train[indices[i][j]]

        plt.subplot(3, 6, i * 6 + j + 2)
        plt.imshow(neighbour.reshape(28, 28), cmap="gray")
        plt.title("N" + str(j + 1) + "\nLabel: " + str(neighbour_label))
        plt.axis("off")

plt.suptitle("Nearest Neighbours Visualisation for 3 Test Images (K=" + str(best_k) + ")")
plt.tight_layout()
plt.show()
