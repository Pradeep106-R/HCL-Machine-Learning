from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import numpy as np
from scipy import stats
import pandas as pd

data = load_breast_cancer()
X = data.data
y = data.target

print("Manual calculation of mean, median, mode for each feature:")
for i, feature in enumerate(data.feature_names):
    feature_data = X[:, i]
    mean_val = np.mean(feature_data)
    median_val = np.median(feature_data)
    mode_val = stats.mode(feature_data, keepdims=True)[0][0]
    print(f"{feature}: Mean={mean_val:.2f}, Median={median_val:.2f}, Mode={mode_val:.2f}")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

summary={}

clf = DecisionTreeClassifier(random_state=42)
clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"F1 Score: {f1:.2f}")

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:")
print(cm)
print("Predicted Labels:")
print(y_pred)