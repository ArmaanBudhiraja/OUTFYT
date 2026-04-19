import json
import pandas as pd

# =========================
# LOAD DATA
# =========================
with open("fashion_dataset_5000.json", "r") as f:
    data = json.load(f)

rows = []
for item in data:
    row = {**item["inputs"], **item["outputs"]}
    rows.append(row)

df = pd.DataFrame(rows)

# =========================
# FUNCTION: TOP CATEGORY
# =========================
def classify_top_category(text):
    text = text.lower()

    if "shirt" in text:
        return "shirt"
    elif "t-shirt" in text or "tee" in text:
        return "tshirt"
    elif "hoodie" in text:
        return "hoodie"
    elif "tank" in text or "cami" in text:
        return "tank"
    elif "blouse" in text:
        return "blouse"
    elif "sweater" in text or "knit" in text:
        return "sweater"
    elif "jacket" in text or "overshirt" in text:
        return "jacket"
    elif "polo" in text:
        return "polo"
    elif "crop" in text:
        return "crop_top"
    else:
        return "tshirt"

# =========================
# FUNCTION: TOP STYLE
# =========================
def classify_top_style(text):
    text = text.lower()

    if "oversized" in text:
        return "oversized"
    elif "fitted" in text:
        return "fitted"
    elif "cropped" in text or "crop" in text:
        return "cropped"
    elif "embroidered" in text:
        return "embroidered"
    elif "printed" in text or "logo" in text:
        return "printed"
    elif "sheer" in text or "mesh" in text:
        return "sheer"
    elif "minimal" in text or "plain" in text:
        return "minimal"
    elif "layered" in text or "over" in text:
        return "layered"
    else:
        return "basic"
# =========================
# FUNCTION: BOTTOM CATEGORY
# =========================
def classify_bottom(text):
    text = text.lower()

    if "jean" in text:
        return "jeans"
    elif "trouser" in text or "pant" in text:
        return "trousers"
    elif "skirt" in text:
        return "skirt"
    elif "short" in text:
        return "shorts"
    elif "cargo" in text:
        return "cargo"
    else:
        return "jeans"
# =========================
# FUNCTION: FOOTWEAR CATEGORY
# =========================
def classify_footwear(text):
    text = text.lower()

    if "sneaker" in text:
        return "sneakers"
    elif "shoe" in text:
        return "formal_shoes"
    elif "boot" in text:
        return "boots"
    elif "heel" in text:
        return "heels"
    elif "loafer" in text:
        return "loafers"
    elif "sandal" in text:
        return "sandals"
    else:
        return "sneakers"

# =========================
# APPLY TRANSFORMATIONS
# =========================
df["top_category"] = df["outfit_top"].apply(classify_top_category)
df["top_style"] = df["outfit_top"].apply(classify_top_style)
df["bottom_category"] = df["outfit_bottom"].apply(classify_bottom)
df["footwear_category"] = df["footwear"].apply(classify_footwear)
df["bmi"] = df["weight_kg"] / ((df["height_cm"]/100) ** 2)
df["body_fit"] = df["body_type"] + "_" + df["style_goal"]
df["occasion_style"] = df["occasion"] + "_" + df["style_goal"]
df["gender_style"] = df["gender"] + "_" + df["style_goal"]
df["style_goal_2"] = df["style_goal"]
df["occasion_2"] = df["occasion"]
# =========================
# CHECK DISTRIBUTION
# =========================
print("\nTop Category Distribution:")
print(df["top_category"].value_counts())

print("\nTop Style Distribution:")
print(df["top_style"].value_counts())

# =========================
# SAVE NEW DATASET
# =========================
df.to_csv("fashion_dataset_with_labels.csv", index=False)

print("\nNew dataset saved as: fashion_dataset_with_labels.csv")