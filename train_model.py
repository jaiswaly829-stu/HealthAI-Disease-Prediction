
import pandas as pd
import numpy as np
import pickle

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load datasets
train_data = pd.read_csv("Training.csv")
test_data = pd.read_csv("Testing.csv")

# 2. Data preprocessing
train_data = train_data.dropna(axis=1, how="all")
test_data = test_data.dropna(axis=1, how="all")

train_data.columns = train_data.columns.str.strip()
test_data.columns = test_data.columns.str.strip()

# Clean disease names
train_data["prognosis"] = train_data["prognosis"].str.strip()
test_data["prognosis"] = test_data["prognosis"].str.strip()

# 3. Separate features and target
X_train = train_data.drop("prognosis", axis=1)
y_train = train_data["prognosis"]

X_test = test_data.drop("prognosis", axis=1)
y_test = test_data["prognosis"]

# Ensure testing features match training features
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 4. Check overlap between training and testing patterns
train_patterns = set(
    pd.util.hash_pandas_object(X_train, index=False)
)

test_patterns = pd.util.hash_pandas_object(X_test, index=False)

overlap = test_patterns.isin(train_patterns).sum()

print("MODEL TRAINING STARTED")
print("----------------------")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of symptoms:", X_train.shape[1])
print("Disease categories:", y_train.nunique())
print("Test patterns also present in training:", overlap)

# 5. Create Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Train the model
model.fit(X_train, y_train)

print("\nModel training completed!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Evaluate model performance
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL EVALUATION")
print("----------------")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 9. Save trained model
with open("disease_model.pkl", "wb") as file:
    pickle.dump(model, file)

# Save symptom columns
with open("symptom_columns.pkl", "wb") as file:
    pickle.dump(list(X_train.columns), file)

print("\nModel saved as disease_model.pkl")
print("Symptoms saved as symptom_columns.pkl")
print("\nPROJECT MODEL READY!")
