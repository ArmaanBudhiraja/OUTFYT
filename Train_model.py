# Importing necessary libraries
import json
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score 
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from xgboost import XGBClassifier
import google.generativeai as genai
import os
genai.configure(api_key=os.getenv("AIzaSyDGujjtORFMy17OOTBc38jIoH0K02d5xvo"))
def generate_styling_text(pred, user):

    prompt = f"""
    User:
    Gender: {user['gender']}
    Occasion: {user['occasion']}
    Style: {user['style_goal']}

    Outfit:
    Top: {pred['top_category']} ({pred['top_style']})
    Bottom: {pred['bottom_category']}
    Shoes: {pred['footwear_category']}

    Generate a stylish, GenZ, aesthetic outfit description.
    Keep it short and cool.
    """

    try:
        model = genai.GenerativeModel("gemini-1.5-flash")

        response = model.generate_content(prompt)

        return response.text

    except Exception as e:
        print("Gemini error:", e)

        # fallback
        return f"Wear a {pred['top_style']} {pred['top_category']} with {pred['bottom_category']} and {pred['footwear_category']}."
# ----------------
# Load Dataset
# ----------------
df = pd.read_csv("fashion_dataset_with_labels.csv")
print(df.head())

# --------------------
# Selecting Features
# --------------------
features = [
    "height_cm", "weight_kg", "age", "bmi",
    "gender", "body_type", "skin_tone",
    "face_shape", "hairstyle",
    "occasion", "style_goal",
    "body_fit", "occasion_style", "gender_style",
    "style_goal_2", "occasion_2"
]
X = df[features].copy()

# --------------------
# Selecting Target
# --------------------
targets = [
    "top_category",
    "top_style",
    "bottom_category",
    "footwear_category"
]
y = df[targets].copy()

# =========================
# ENCODE TARGETS
# =========================
target_encoders = {}

for col in targets:
    le = LabelEncoder()
    y[col] = le.fit_transform(y[col])
    target_encoders[col] = le

# ---------------------
# Train-Test Split
# ---------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# Preprocessing Pipeline
# -----------------------
categorical_cols = [
    "gender", "body_type", "skin_tone",
    "face_shape", "hairstyle",
    "occasion", "style_goal",
    "body_fit", "occasion_style", "gender_style",
    "style_goal_2", "occasion_2"
]
numerical_cols = ["height_cm", "weight_kg", "age", "bmi"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numerical_cols)
    ]
)

# -----------------------
# Model Pipeline
# -----------------------
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", MultiOutputClassifier(
        XGBClassifier(
            n_estimators=300, 
            learning_rate=0.1,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42)
    ))
])

# -----------------------
# Train Model
# -----------------------
model.fit(X_train, y_train)

# -----------------------
# Evaluate Model
# -----------------------
y_pred = model.predict(X_test)

# Evaluate each output separately
for i, col in enumerate(targets):
    acc = accuracy_score(y_test[col], y_pred[:, i])
    print(f"{col}: {acc:.2f}")

# =========================
# TOP-K FUNCTION
# =========================
def get_top_k(pred_probs, encoder, k=3):
    top_indices = np.argsort(pred_probs)[-k:][::-1]
    return encoder.inverse_transform(top_indices)

# =========================
# RULE ENGINE
# =========================
def rule_adjustment(pred, user):

    if user["style_goal"] == "minimal":
        pred["top_style"] = "minimal"

    if user["body_type"] == "plus":
        if pred["bottom_category"] == "skirt":
            pred["bottom_category"] = "trousers"

    if pred["top_category"] == "other":
        pred["top_category"] = "tshirt"

    if pred["footwear_category"] == "other":
        pred["footwear_category"] = "sneakers"

    return pred

# -----------------------
# Prediction Function
# -----------------------
def predict_outfit(user_input):
    user_input["bmi"] = user_input["weight_kg"] / ((user_input["height_cm"]/100) ** 2)
    user_input["body_fit"] = user_input["body_type"] + "_" + user_input["style_goal"]
    user_input["occasion_style"] = user_input["occasion"] + "_" + user_input["style_goal"]
    user_input["gender_style"] = user_input["gender"] + "_" + user_input["style_goal"]
    user_input["style_goal_2"] = user_input["style_goal"]
    user_input["occasion_2"] = user_input["occasion"]
    input_df = pd.DataFrame([user_input])
    X_transformed = model.named_steps["preprocessor"].transform(input_df)
    result = {}
    for i, col in enumerate(targets):
        clf = model.named_steps["classifier"].estimators_[i]
        probs = clf.predict_proba(X_transformed)[0]
        top_k = get_top_k(probs, target_encoders[col], k=3)
        result[col] = list(top_k)

    # --- pick best (first) ---
    final_pred = {k: v[0] for k, v in result.items()}

    # --- apply rules ---
    final_pred = rule_adjustment(final_pred, user_input)

    return {
        "final": final_pred,
        "alternatives": result
    }

# -----------------------
# Prediction Function
# -----------------------
user = {
    "height_cm": 170,
    "weight_kg": 70,
    "age": 22,
    "gender": "male",
    "body_type": "average",
    "skin_tone": "wheatish",
    "face_shape": "oval",
    "hairstyle": "short",
    "occasion": "date",
    "style_goal": "minimal"
}

result = predict_outfit(user)
text = generate_styling_text(result["final"], user)

print("\nStyled Output:\n", text)