import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.svm import SVC, LinearSVC

from imblearn.over_sampling import SMOTE
from sklearn.utils import shuffle

# -----------------------------
# Create folder for models
# -----------------------------
os.makedirs("models_unsw2", exist_ok=True)

# -----------------------------
# Load dataset
# -----------------------------
print("Loading UNSW training data...")
df = pd.read_csv("UNSW_NB15_training-set.csv")

# -----------------------------
# One-hot encode categorical columns
# -----------------------------
print("One-hot encoding categorical columns...")
cat_cols = ["proto", "service", "state"]
df = pd.get_dummies(df, columns=cat_cols)

# -----------------------------
# Features and label
# -----------------------------
X = df.drop(["id", "attack_cat", "label"], axis=1)
y = df["label"]

print("Original dataset shape:", X.shape)

# -----------------------------
# ✅ SAVE TRAINING COLUMNS (VERY IMPORTANT)
# -----------------------------
train_columns = X.columns.tolist()
joblib.dump(train_columns, "models_unsw2/train_columns.pkl")

# -----------------------------
# Balance dataset
# -----------------------------
print("Balancing dataset with SMOTE...")
smote = SMOTE(random_state=42)
X_bal, y_bal = smote.fit_resample(X, y)

# Shuffle
X_bal, y_bal = shuffle(X_bal, y_bal, random_state=42)

print("Balanced dataset shape:", X_bal.shape)

# -----------------------------
# Scale features
# -----------------------------
print("Scaling features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_bal)

joblib.dump(scaler, "models_unsw2/scaler.pkl")

# -----------------------------
# Define models
# -----------------------------
models = {
    "lr": LogisticRegression(max_iter=1000),
    "nb": GaussianNB(),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "dt": DecisionTreeClassifier(),
    "rf": RandomForestClassifier(n_estimators=100, random_state=42),
    "ab": AdaBoostClassifier(n_estimators=100, algorithm="SAMME", random_state=42),

    # Heavy models (trained on small subset)
    "svm_rbf": SVC(kernel="rbf", C=10, gamma='scale', probability=True),
    "svm_linear": LinearSVC(max_iter=5000, dual=False)
}

# -----------------------------
# Train models
# -----------------------------
print("\nTraining models...\n")

for name, model in models.items():

    if name in ["svm_rbf", "svm_linear"]:
        subset_size = int(0.05 * X_scaled.shape[0])
        print(f"Training {name} on 5% of dataset ({subset_size} samples)...")
        model.fit(X_scaled[:subset_size], y_bal[:subset_size])
    else:
        print(f"Training {name} on full dataset ({X_scaled.shape[0]} samples)...")
        model.fit(X_scaled, y_bal)

    joblib.dump(model, f"models_unsw2/{name}.pkl")

print("\n✅ All models trained and saved successfully!")