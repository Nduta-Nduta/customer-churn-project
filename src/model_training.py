import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import joblib
import os

# --------------------------
# Load dataset
# --------------------------
df = pd.read_csv("../data/processed_churn.csv")
df.columns = df.columns.str.strip()  # remove spaces

# --------------------------
# Automatically find churn column
# --------------------------
target_candidates = [col for col in df.columns if "churn" in col.lower()]
if not target_candidates:
    raise ValueError("No column containing 'churn' found as target.")
target_col = target_candidates[0]

X = df.drop(columns=[target_col])
y = df[target_col]

# --------------------------
# Numeric and categorical columns
# --------------------------
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# --------------------------
# Train/test split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# --------------------------
# Preprocessing pipeline
# --------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
    ]
)

# --------------------------
# Full pipeline with logistic regression
# --------------------------
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000))
])

# --------------------------
# Train the model
# --------------------------
pipeline.fit(X_train, y_train)

# --------------------------
# Save the pipeline
# --------------------------
os.makedirs("../models", exist_ok=True)
joblib.dump(pipeline, "../models/churn_pipeline.pkl")
print("Pipeline saved successfully to ../models/churn_pipeline.pkl")
