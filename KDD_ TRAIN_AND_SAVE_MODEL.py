# train_and_save_models3.py is more advance in this one we are adding dataset balance for all models  Using imbalanced-learn library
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
from imblearn.over_sampling import RandomOverSampler
from sklearn.utils import shuffle

# -----------------------------
# Create models folder
# -----------------------------
os.makedirs("models", exist_ok=True)

# -----------------------------
# Load full KDD dataset
# -----------------------------
df = pd.read_csv("kddtrain.csv", header=None)  # no column names
X = df.iloc[:, 1:]
y = df.iloc[:, 0]

# -----------------------------
# Balance dataset using oversampling
# -----------------------------
ros = RandomOverSampler(random_state=42)
X_balanced, y_balanced = ros.fit_resample(X, y)
print(f"Balanced dataset shape: {X_balanced.shape}, {np.bincount(y_balanced)}")  # check counts

# Shuffle balanced dataset
X_balanced, y_balanced = shuffle(X_balanced, y_balanced, random_state=42)

# -----------------------------
# Subsets for training
# -----------------------------
subset_10 = int(0.10 * X_balanced.shape[0])
X_10 = X_balanced[:subset_10]
y_10 = y_balanced[:subset_10]

subset_5 = int(0.05 * X_balanced.shape[0])
X_5 = X_balanced[:subset_5]
y_5 = y_balanced[:subset_5]

# -----------------------------
# Scale features
# -----------------------------
scaler_10 = StandardScaler()
X_10_scaled = scaler_10.fit_transform(X_10)
joblib.dump(scaler_10, "models/scaler_10.pkl")

scaler_5 = StandardScaler()
X_5_scaled = scaler_5.fit_transform(X_5)
joblib.dump(scaler_5, "models/scaler_5.pkl")

# -----------------------------
# Define all models
# -----------------------------
models = {
    "lr": LogisticRegression(max_iter=1000),
    "nb": GaussianNB(),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "dt": DecisionTreeClassifier(),
    "rf": RandomForestClassifier(n_estimators=100, random_state=42),
    "ab": AdaBoostClassifier(n_estimators=100, algorithm="SAMME", random_state=42),
    "svm_rbf": SVC(kernel='rbf', probability=True),
    "svm_linear": LinearSVC(max_iter=10000)
}

# -----------------------------
# Train & save models
# -----------------------------
for name, model in models.items():
    if name == "svm_linear":
        print(f"Training {name} on 5% balanced subset (~{X_5.shape[0]} rows)...")
        model.fit(X_5_scaled, y_5)
        joblib.dump(model, f"models/{name}.pkl")
    else:
        print(f"Training {name} on 10% balanced subset (~{X_10.shape[0]} rows)...")
        model.fit(X_10_scaled, y_10)
        joblib.dump(model, f"models/{name}.pkl")

print("✅ All 8 models trained and saved successfully on balanced data")
