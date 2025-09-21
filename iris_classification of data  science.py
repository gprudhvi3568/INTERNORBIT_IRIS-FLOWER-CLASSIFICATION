# iris_classification.py
"""
Iris Flower Classification using Machine Learning
-------------------------------------------------
This script:
1. Loads the Iris dataset
2. Explores the data (EDA + plots)
3. Splits into train/test
4. Scales features
5. Trains and compares multiple models
6. Evaluates the best model
7. Shows feature importances
8. Saves the model + scaler
9. Provides a helper function for predictions

Run:
    python iris_classification.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

# ------------------ 1. Load dataset ------------------
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = [target_names[i] for i in y]

print("\n--- First 10 rows ---")
print(df.head(10))

print("\n--- Species distribution ---")
print(df['species'].value_counts())

# ------------------ 2. Visualization (EDA) ------------------
plt.figure(figsize=(6, 4))
plt.scatter(df['sepal length (cm)'], df['sepal width (cm)'], c=y)
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Sepal Width (cm)')
plt.title('Sepal Length vs Width')
plt.show()

plt.figure(figsize=(6, 4))
plt.scatter(df['petal length (cm)'], df['petal width (cm)'], c=y)
plt.xlabel('Petal Length (cm)')
plt.ylabel('Petal Width (cm)')
plt.title('Petal Length vs Width')
plt.show()

# ------------------ 3. Train/test split ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nTraining samples: {len(X_train)}, Test samples: {len(X_test)}")

# ------------------ 4. Compare models ------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

print("\n--- Cross-validation (5-fold) on training set ---")
for name, model in models.items():
    scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")
    print(f"{name:20s} | mean={scores.mean():.4f}, std={scores.std():.4f}")

# ------------------ 5. Train final model (Random Forest) ------------------
best_model = RandomForestClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train_scaled, y_train)

y_pred = best_model.predict(X_test_scaled)
print(f"\nTest Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=target_names))

# Confusion matrix

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.xticks([0, 1, 2], target_names, rotation=45)
plt.yticks([0, 1, 2], target_names)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm[i, j], ha="center", va="center")
plt.tight_layout()
plt.show()

# ------------------ 6. Feature importances ------------------
importances = best_model.feature_importances_
plt.figure(figsize=(6, 4))
plt.bar(range(len(importances)), importances)
plt.xticks(range(len(importances)), feature_names, rotation=45)
plt.title("Feature Importances (Random Forest)")
plt.tight_layout()
plt.show()

# ------------------ 7. Save model ------------------
artifacts = {
    "model": best_model,
    "scaler": scaler,
    "feature_names": feature_names,
    "target_names": target_names
}
joblib.dump(artifacts, "iris_rf_model.pkl")
print("\nModel + Scaler saved as iris_rf_model.pkl")

# ------------------ 8. Prediction helper ------------------
def predict_species(sample):
    """
    Predict species from a list: [sepal_len, sepal_wid, petal_len, petal_wid]
    """

    arr = np.array(sample).reshape(1, -1)
    arr_scaled = scaler.transform(arr)
    pred = best_model.predict(arr_scaled)[0]
    return target_names[pred]

# Example
example = [5.1, 3.5, 1.4, 0.2]
print(f"\nExample input: {example} -> Predicted species: {predict_species(example)}")
print scaled species from the list are transform prediction heleper function   speal reshape 
print) 



    )