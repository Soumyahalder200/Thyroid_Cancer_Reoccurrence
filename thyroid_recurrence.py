import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from xgboost import XGBClassifier
import joblib

print("\n🔹 Loading dataset...")
df = pd.read_csv("dataset.csv")
print(f"✅ Dataset loaded with shape: {df.shape}")

# ✅ Expected columns based on dataset description
expected_cols = [
    'Age', 'Gender', 'Smoking', 'Hx Smoking', 'Hx Radiotherapy',
    'Thyroid Function', 'Physical Examination', 'Adenopathy', 'Pathology',
    'Focality', 'Risk', 'T', 'N', 'M', 'Stage', 'Response', 'Recurred'
]

# ✅ Auto-create missing columns if not present
for col in expected_cols:
    if col not in df.columns:
        print(f"⚠️ Missing column detected: {col} → Filling with 'Unknown'")
        df[col] = 'Unknown'

# ✅ Clean column names (trim spaces)
df.columns = df.columns.str.strip()

# ✅ Convert target column ("Recurred") to numeric 0/1
if df['Recurred'].dtype == 'object':
    df['Recurred'] = df['Recurred'].str.strip().str.lower().map({'yes': 1, 'no': 0})
df['Recurred'] = df['Recurred'].fillna(0).astype(int)

# ✅ Define features and target
X = df.drop(columns=['Recurred'])
y = df['Recurred']

# ✅ Identify categorical & numeric columns
categorical_cols = [
    'Gender', 'Smoking', 'Hx Smoking', 'Hx Radiotherapy',
    'Thyroid Function', 'Physical Examination', 'Adenopathy',
    'Pathology', 'Focality', 'Risk', 'T', 'N', 'M', 'Stage', 'Response'
]
numerical_cols = ['Age']

print(f"📊 Numerical: {numerical_cols}")
print(f"📊 Categorical: {categorical_cols}")

# ✅ Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ✅ Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)

# ✅ Model
model = XGBClassifier(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5,
    random_state=42,
    eval_metric='logloss'
)

# ✅ Pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('model', model)
])

# ✅ Cross-validation
print("\n🔹 Training model (5-fold CV)...")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring='roc_auc', n_jobs=-1)
print(f"✅ Mean ROC-AUC (CV): {scores.mean():.4f}")

# ✅ Train final model
print("\n🔹 Training final model...")
pipeline.fit(X_train, y_train)

# ✅ Evaluate
preds = pipeline.predict(X_test)
probs = pipeline.predict_proba(X_test)[:, 1]

print(f"✅ Accuracy: {accuracy_score(y_test, preds):.4f}")
print(f"✅ ROC-AUC: {roc_auc_score(y_test, probs):.4f}")
print("\nClassification Report:\n", classification_report(y_test, preds))

# ✅ Save model
joblib.dump(pipeline, "thyroid_model.pkl")
print("\n💾 Model saved as thyroid_model.pkl")
