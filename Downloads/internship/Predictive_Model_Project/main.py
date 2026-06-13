import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==================================
# Create folders
# ==================================
os.makedirs("visualizations", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ==================================
# Load Dataset
# ==================================
df = pd.read_csv("dataset.csv")

print("Dataset Shape:", df.shape)
print("\nFirst 5 Rows:")
print(df.head())

# ==================================
# Remove Student_ID if present
# ==================================
if "Student_ID" in df.columns:
    df.drop("Student_ID", axis=1, inplace=True)

# ==================================
# Handle Missing Values
# ==================================

for col in df.columns:

    if pd.api.types.is_numeric_dtype(df[col]):
        df[col] = df[col].fillna(df[col].median())

    else:
        df[col] = df[col].fillna(df[col].mode()[0])

# ==================================
# Encode ALL categorical columns
# ==================================

from sklearn.preprocessing import LabelEncoder

for col in df.columns:

    if not pd.api.types.is_numeric_dtype(df[col]):
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# ==================================
# Target Variable
# ==================================
target_column = "Burnout_Risk_Level"

X = df.drop(columns=[target_column])
y = df[target_column]
print("\nData Types:")
print(df.dtypes)

# ==================================
# Train Test Split
# ==================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ==================================
# Random Forest Model
# ==================================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)
joblib.dump(model, "models/random_forest_model.pkl", compress=3)
model.fit(X_train, y_train)

# ==================================
# Prediction
# ==================================
y_pred = model.predict(X_test)

# ==================================
# Evaluation
# ==================================
accuracy = accuracy_score(y_test, y_pred)

print("\nAccuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==================================
# Confusion Matrix
# ==================================
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig("visualizations/confusion_matrix.png")
plt.close()

# ==================================
# Feature Importance
# ==================================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10, 6))
sns.barplot(
    data=importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.tight_layout()

plt.savefig("visualizations/feature_importance.png")
plt.close()

# ==================================
# Save Model
# ==================================
joblib.dump(
    model,
    "models/random_forest_model.pkl"
)

print("\nFiles Generated Successfully:")
print("visualizations/confusion_matrix.png")
print("visualizations/feature_importance.png")
print("models/random_forest_model.pkl")