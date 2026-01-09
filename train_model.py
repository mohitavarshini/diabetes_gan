# train_diabetes_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import joblib
import json
import os

# Load data (update the path accordingly)
data_path = os.path.join(os.path.dirname(__file__), 'synthetic_data.csv')
df = pd.read_csv(data_path)

# Drop the 'Id' column if it exists
if 'Id' in df.columns:
    df = df.drop(columns=['Id'])

# Convert Outcome to binary labels (if needed)
df['Outcome'] = (df['Outcome'] > 0.5).astype(int)

# Separate features and target
X = df.drop('Outcome', axis=1)
y = df['Outcome']
feature_names = X.columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply SMOTE to balance the dataset
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

# Train logistic regression model
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_resampled, y_resampled)

# Save the model and scaler
joblib.dump(model, "local_model.joblib")
joblib.dump(scaler, "scaler.joblib")

# Evaluate model
conf_matrix = confusion_matrix(y_test, model.predict(X_test)).tolist()
class_report = classification_report(y_test, model.predict(X_test), output_dict=True)
coefficients = model.coef_[0]
feature_importance = dict(zip(feature_names, coefficients))

# Create output JSON
output_for_llm = {
    "confusion_matrix": conf_matrix,
    "classification_report": class_report,
    "feature_importance": feature_importance
}

output_json = json.dumps(output_for_llm, indent=2)

# Optional: Save evaluation report
with open("model_evaluation.json", "w") as f:
    f.write(output_json)

print("✅ Model training complete. Files saved:")
print("- local_model.joblib")
print("- scaler.joblib")
print("- model_evaluation.json")
