import pandas as pd
import pickle
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

df = pd.read_csv("data/cleaned_appointments.csv")

# Remove columns that should not be used for prediction
columns_to_drop = [
    "patient_id",
    "appointment_id",
    "scheduled_day",
    "appointment_day",
    "no_show"
]

df = df.drop(columns=columns_to_drop)

X = df.drop(columns=["no_show_binary"])
y = df["no_show_binary"]

categorical_features = X.select_dtypes(include=["object", "category"]).columns
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", StandardScaler(), numeric_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

print("Model results:")
print("Accuracy:", round(accuracy, 3))
print("Precision:", round(precision, 3))
print("Recall:", round(recall, 3))
print("F1 Score:", round(f1, 3))

print("\nClassification report:")
print(classification_report(y_test, predictions))

Path("models").mkdir(exist_ok=True)

with open("models/no_show_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved to models/no_show_model.pkl")