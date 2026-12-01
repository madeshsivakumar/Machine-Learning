import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# 1. Load Dataset
digits = load_digits()
X = digits.data / 16.0
y = digits.target

# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Visualize Training Data
plt.figure(figsize=(10, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(X_train[i].reshape(8, 8), cmap="gray")
    plt.title("Label: " + str(y_train[i]))
    plt.axis("off")

plt.suptitle("Before KNN: Raw Handwritten Digit Samples (Training Set)")
plt.tight_layout()
plt.show()

# 4. KNN Accuracy Comparison
k_values = [1, 3, 5, 7, 9, 11]
accuracies = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100
    accuracies.append(accuracy)

    print("K =", k, "Test Accuracy:", round(accuracy, 2), "%")

# 5. Plot Accuracy vs K
plt.figure(figsize=(8, 5))
plt.plot(k_values, accuracies, marker="o")

plt.title("KNN Handwritten Digit Recognition: Accuracy vs K")
plt.xlabel("Number of Neighbours (K)")
plt.ylabel("Test Accuracy (%)")
plt.xticks(k_values)
plt.grid(True)

for i, acc in enumerate(accuracies):
    plt.text(k_values[i], acc + 0.1, str(round(acc, 2)) + "%", ha="center")

plt.show()

# 6. Train Final KNN Model (K=5)
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean")
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

print("\nFinal KNN Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")

# 7. Nearest Neighbours Visualization for 3 Test Images
test_images = X_test[:3]
test_labels = y_test[:3]

distances, indices = knn.kneighbors(test_images, n_neighbors=5)

plt.figure(figsize=(12, 7))

for i in range(3):
    # Display Test Image
    plt.subplot(3, 6, i * 6 + 1)
    plt.imshow(test_images[i].reshape(8, 8), cmap="Blues")
    prediction = knn.predict([test_images[i]])[0]
    plt.title("Test " + str(i + 1) + "\nActual: " + str(test_labels[i]) +
              "\nPred: " + str(prediction))
    plt.axis("off")

    # Display 5 Nearest Neighbours
    for j in range(5):
        neighbour_index = indices[i][j]
        neighbour_image = X_train[neighbour_index]
        neighbour_label = y_train[neighbour_index]

        plt.subplot(3, 6, i * 6 + j + 2)
        plt.imshow(neighbour_image.reshape(8, 8), cmap="gray")
        plt.title("Nbr " + str(j + 1) +
                  "\nLabel: " + str(neighbour_label) +
                  "\nd: " + str(round(distances[i][j], 2)))
        plt.axis("off")

plt.suptitle("Nearest Neighbours Visualisation for 3 Test Images (K=5)")
plt.tight_layout()
plt.show()
