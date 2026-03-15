import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.feature_selection import SelectKBest, f_regression

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor


# ========================
# 1️⃣ Load Data
# ========================

df = pd.read_csv("train.csv")


# ========================
# 2️⃣ Handle Missing Values
# ========================

df = df.fillna(df.median(numeric_only=True))
df = df.fillna("None")


# ========================
# 3️⃣ Feature Engineering
# ========================

df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

df["HouseAge"] = 2026 - df["YearBuilt"]

df["TotalBath"] = df["FullBath"] + (0.5 * df["HalfBath"])

df["QualityArea"] = df["OverallQual"] * df["GrLivArea"]

df["TotalPorch"] = (
    df["OpenPorchSF"]
    + df["WoodDeckSF"]
    + df["EnclosedPorch"]
)


# ========================
# 4️⃣ Convert Categorical
# ========================

df = pd.get_dummies(df, drop_first=True)


# ========================
# 5️⃣ Remove correlated
# ========================

corr_matrix = df.corr().abs()

upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

to_drop = [
    column for column in upper.columns
    if any(upper[column] > 0.90)
]

df = df.drop(columns=to_drop)

print("Removed correlated features:", len(to_drop))

# Store columns after correlation removal (this is what selector sees)
columns_after_correlation_removal = df.columns.tolist()


# ========================
# 6️⃣ Feature Selection
# ========================

X = df.drop("SalePrice", axis=1)

y = np.log1p(df["SalePrice"])

# Store original columns before feature selection
original_columns = X.columns.tolist()

selector = SelectKBest(score_func=f_regression, k=50)

X_selected = selector.fit_transform(X, y)

selected_features = X.columns[selector.get_support()]

print("\nSelected Features:")
print(selected_features)

X = df[selected_features]


# ========================
# 7️⃣ Split Data
# ========================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

y_test_real = np.expm1(y_test)


# ========================
# 🌳 RandomForest
# ========================

rf = RandomForestRegressor(
    n_estimators=500,
    max_depth=25,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = np.expm1(rf.predict(X_test))


# ========================
# 🚀 XGBoost
# ========================

xgb = XGBRegressor(
    n_estimators=1200,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)

xgb.fit(X_train, y_train)

xgb_pred = np.expm1(xgb.predict(X_test))


# ========================
# 🌿 GradientBoosting
# ========================

gbr = GradientBoostingRegressor(
    n_estimators=600,
    learning_rate=0.03,
    max_depth=4
)

gbr.fit(X_train, y_train)

gbr_pred = np.expm1(gbr.predict(X_test))


# ========================
# 📊 Evaluation
# ========================

def evaluate(name, pred):
    
    rmse = np.sqrt(mean_squared_error(y_test_real, pred))
    r2 = r2_score(y_test_real, pred)

    print(f"\n{name}")
    print("RMSE:", rmse)
    print("R2:", r2)

    return r2


rf_r2 = evaluate("RandomForest", rf_pred)

xgb_r2 = evaluate("XGBoost", xgb_pred)

gbr_r2 = evaluate("GradientBoosting", gbr_pred)


# ========================
# 🧠 Ensemble Model
# ========================

final_pred = (
    0.5 * xgb_pred +
    0.3 * rf_pred +
    0.2 * gbr_pred
)

print("\n🏆 Ensemble Model")

ensemble_rmse = np.sqrt(mean_squared_error(y_test_real, final_pred))
ensemble_r2 = r2_score(y_test_real, final_pred)

print("RMSE:", ensemble_rmse)
print("R2:", ensemble_r2)


# ========================
# 🧪 Test Data Evaluation
# ========================

# Load test data
test_df = pd.read_csv("test.csv")
test_ids = test_df["Id"]

# Apply same preprocessing as training data
test_df = test_df.fillna(test_df.median(numeric_only=True))
test_df = test_df.fillna("None")

# Feature engineering
test_df["TotalSF"] = test_df["TotalBsmtSF"] + test_df["1stFlrSF"] + test_df["2ndFlrSF"]
test_df["HouseAge"] = 2026 - test_df["YearBuilt"]
test_df["TotalBath"] = test_df["FullBath"] + (0.5 * test_df["HalfBath"])
test_df["QualityArea"] = test_df["OverallQual"] * test_df["GrLivArea"]
test_df["TotalPorch"] = (
    test_df["OpenPorchSF"]
    + test_df["WoodDeckSF"]
    + test_df["EnclosedPorch"]
)

# Convert categorical
test_df = pd.get_dummies(test_df, drop_first=True)

# Align test data with training data BEFORE feature selection
# Add missing columns with zeros
for col in columns_after_correlation_removal:
    if col not in test_df.columns:
        test_df[col] = 0

# Remove extra columns not in training data and drop SalePrice if present
test_df = test_df[columns_after_correlation_removal]

# Remove SalePrice from test data if it exists (it shouldn't, but just in case)
if 'SalePrice' in test_df.columns:
    test_df = test_df.drop('SalePrice', axis=1)

# Select the same features using the already fitted selector
test_X_selected = selector.transform(test_df)
test_X = pd.DataFrame(test_X_selected, columns=selected_features)

# Make predictions on test data
print("\n" + "="*50)
print("🧪 TEST DATA PREDICTIONS")
print("="*50)

rf_test_pred = np.expm1(rf.predict(test_X))
xgb_test_pred = np.expm1(xgb.predict(test_X))
gbr_test_pred = np.expm1(gbr.predict(test_X))

# Ensemble predictions on test data
final_test_pred = (
    0.5 * xgb_test_pred +
    0.3 * rf_test_pred +
    0.2 * gbr_test_pred
)

# Create submission file
submission = pd.DataFrame({
    'Id': test_ids,
    'SalePrice': final_test_pred
})

submission.to_csv('submission.csv', index=False)
print(f"\n✅ Submission file created with {len(submission)} predictions")
print(f"📊 Price range: ${final_test_pred.min():,.0f} - ${final_test_pred.max():,.0f}")
print(f"📈 Mean predicted price: ${final_test_pred.mean():,.0f}")

# Display sample predictions
print("\n📋 Sample Predictions:")
print(submission.head(10))


# ========================
# Best Model
# ========================

scores = {
    "RandomForest": rf_r2,
    "XGBoost": xgb_r2,
    "GradientBoosting": gbr_r2,
    "Ensemble": ensemble_r2
}

best = max(scores, key=scores.get)

print("\n🔥 Best Model:", best)