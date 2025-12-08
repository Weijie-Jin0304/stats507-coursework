import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ======================================================
# 1. Load Data
# ======================================================
df = pd.read_csv("all_seasons.csv")

# ======================================================
# 2. Data Cleaning
# ======================================================
df_clean = df.fillna(0)

# Extract numeric season year from "1996-97"
df_clean["season_year"] = df_clean["season"].str[:4].astype(int)

# Construct contextual variables
df_clean["era"] = pd.cut(
    df_clean["season_year"],
    bins=[1995, 2005, 2015, 2023],
    labels=["Early_Era", "Mid_Era", "Modern_Era"]
)

df_clean["starter"] = (df_clean["gp"] > 40).astype(int)
df_clean["usage_tier"] = pd.qcut(df_clean["usg_pct"], 3, labels=["Low", "Medium", "High"])

# Interaction term
df_clean["usg_ts_interaction"] = df_clean["usg_pct"] * df_clean["ts_pct"]

# ======================================================
# 3. Variables to use
# ======================================================
vars_core = [
    "pts", "age", "player_height", "player_weight",
    "ast", "reb", "net_rating", 
    "oreb_pct", "dreb_pct", 
    "usg_pct", "ts_pct", "ast_pct",
    "gp", "usg_ts_interaction"
]

# ======================================================
# 4. Descriptive Statistics
# ======================================================
desc_stats = df_clean[vars_core].describe().T
print("\n=== Descriptive Statistics ===")
print(desc_stats)

# Save table
desc_stats.to_csv("desc_stats.csv")

# ======================================================
# 5. Correlation Matrix
# ======================================================
corr_table = df_clean[vars_core].corr()
print("\n=== Correlation Matrix ===")
print(corr_table)

corr_table.to_csv("correlation_table.csv")

# Plot correlation heatmap
plt.figure(figsize=(14, 12))
sns.heatmap(corr_table, annot=False, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("correlation_heatmap.png")
plt.show()



# ======================================================
# 6. Histograms for All Variables
# ======================================================
for col in vars_core:
    plt.figure(figsize=(6,4))
    df_clean[col].hist(bins=30)
    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Count")
    plt.savefig(f"hist_{col}.png")
    plt.show()

# ======================================================
# 7. Boxplots for Outlier Inspection
# ======================================================
for col in vars_core:
    plt.figure(figsize=(6,4))
    plt.boxplot(df_clean[col])
    plt.title(f"Boxplot of {col}")
    plt.ylabel(col)
    plt.savefig(f"boxplot_{col}.png")
    plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load and preprocess
df = pd.read_csv("all_seasons.csv").fillna(0)
df["season_year"] = df["season"].str[:4].astype(int)
df["era"] = pd.cut(df["season_year"], bins=[1995,2005,2015,2023], labels=["Early","Mid","Modern"])
df["starter"] = (df["gp"] > 40).astype(int)
df["usage_tier"] = pd.qcut(df["usg_pct"], 3, labels=["Low","Medium","High"])
df["interaction"] = df["usg_pct"] * df["ts_pct"]

# Core features
vars_core = [
    "age","player_height","player_weight","ast","reb","net_rating",
    "oreb_pct","dreb_pct","usg_pct","ts_pct","ast_pct","gp","interaction"
]

X = df[vars_core]
y = df["pts"]

# 80/20 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Fit OLS
ols = LinearRegression()
ols.fit(X_train, y_train)

# Predictions
y_pred_ols = ols.predict(X_test)

# Metrics
print("OLS R²:", r2_score(y_test, y_pred_ols))
print("OLS RMSE:", mean_squared_error(y_test, y_pred_ols)**0.5)

# Coefficient plot
coef = pd.Series(ols.coef_, index=vars_core)
coef.sort_values().plot(kind="barh", figsize=(7,6))
plt.title("OLS Coefficients")
plt.tight_layout()
plt.show()
lasso = Lasso(max_iter=50000)
params = {"alpha": np.logspace(-3, 1, 30)}

grid = GridSearchCV(lasso, params, cv=5)
grid.fit(X_train, y_train)

print("Best Lasso alpha:", grid.best_params_)
print("Lasso R²:", r2_score(y_test, grid.predict(X_test)))

# Coefficient path plot
coefs = []
alphas = np.logspace(-3, 1, 30)

for a in alphas:
    lasso = Lasso(alpha=a, max_iter=50000)
    lasso.fit(X_train, y_train)
    coefs.append(lasso.coef_)

plt.figure(figsize=(10,6))
plt.plot(alphas, coefs)
plt.xscale("log")
plt.xlabel("Alpha")
plt.ylabel("Coefficients")
plt.title("Lasso Regularization Path")
plt.legend(vars_core, bbox_to_anchor=(1.05, 1))
plt.tight_layout()
plt.show()

rf = RandomForestRegressor(
    n_estimators=500,
    random_state=42,
    max_depth=None
)
rf.fit(X_train, y_train)

# Predictions
y_pred_rf = rf.predict(X_test)

print("Random Forest R²:", r2_score(y_test, y_pred_rf))
print("RF RMSE:", mean_squared_error(y_test, y_pred_rf)**0.5)

# Feature importance plot
imp = pd.Series(rf.feature_importances_, index=vars_core)
imp.sort_values().plot(kind="barh", figsize=(7,6))
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.show()



