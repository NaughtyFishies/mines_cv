import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def fix_orientation(X):
    return np.array([x.reshape(28,28, order='F').flatten() for x in X])

emnist = fetch_openml(name='EMNIST_Balanced', version=1, as_frame=False)
X_raw = emnist["data"]
y = emnist["target"].astype(np.int32)  # labels are strings, convert to int
print("Fixing EMNIST orientation...")
X = fix_orientation(X_raw)

print(f"Dataset shape: {X.shape}")
print(f"Number of samples: {len(X)}, Number of classes: {len(np.unique(y))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# Optionally, subsample training data for faster demo
n_train = 80000
X_train_small = X_train[:n_train]
y_train_small = y_train[:n_train]

print(f"Number of training samples: {len(X_train_small)}")
print(f"Number of testing samples: {len(X_test)}")

k = 10  # number of nearest neighbors
print(f"Training KNN classifier with k={k}...")
knn = KNeighborsClassifier(n_neighbors=k, n_jobs=-1)
knn.fit(X_train_small, y_train_small)

# Test and evaluate
print("Evaluating on test set...")
y_pred = knn.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print(f"\nAccuracy: {acc:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Visualize confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(13, 13))
plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.title("Confusion Matrix (KNN (k=10) on EMNIST)")
plt.colorbar()
tick_marks = np.arange(47)
plt.xticks(tick_marks, tick_marks)
plt.yticks(tick_marks, tick_marks)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")

# Annotate numbers inside the matrix
thresh = cm.max() / 2
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j, i, format(cm[i, j], "d"),
            ha="center", va="center",
            color="white" if cm[i, j] > thresh else "black"
        )
plt.tight_layout()
plt.show()

# Visualize some predictions
fig, ax = plt.subplots(3, 6, figsize=(10, 7))
for i, axi in enumerate(ax.flat):
    axi.imshow(X_test[i].reshape(28, 28), cmap='gray')
    axi.set_title(f"True: {y_test[i]}\nPred: {y_pred[i]}")
    axi.axis('off')
plt.suptitle("KNN Predictions on EMNIST Digits")
plt.show()