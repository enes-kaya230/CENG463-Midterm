# %% [markdown]
# # CENG 463 — Take-Home Midterm | Question 3
# ## Numerical Regression, Regularisation and Generalisation (Ames Housing)
#
# **Dataset:** Ames, Iowa residential sales 2006–2010 (De Cock, 2011, *Journal of Statistics Education* 19(3)),
# original file `AmesHousing.txt` (2,930 sales, 82 columns) from the journal's data archive.
# **Target:** `SalePrice` in US dollars (continuous).
#
# **Lecture anchors:** Lecture 4 (numerical regression, k-NN price models, normalisation of heterogeneous
# variables), Lab 04 (train/validation/test, scaling inside pipelines, MAE/RMSE/R², residual diagnostics,
# model comparison, one-time test evaluation), Lab 05 (trees, Random Forest, Gradient Boosting), Lecture 7 and
# Lab 07 §1 (bias, variance and diversity).
#
# **Protocol.** Label-free cleaning rules are applied to all rows; the split is fixed before any learned
# transformation and before any look at the target (its distribution, skewness and outliers are inspected on the
# training partition only); imputation, scaling and encoding are fitted inside pipelines on training data/folds only;
# hyperparameters are tuned by 5-fold CV on the training partition; the validation partition is used for
# diagnostics; the test partition is evaluated once at the very end.

# %% [markdown]
# ## 0. Setup

# %%
import sys
import warnings
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "ceng463_common.py").exists())
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge, RidgeCV
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

import ceng463_common as C

warnings.filterwarnings("ignore", category=ConvergenceWarning)
C.set_plot_style()
np.random.seed(C.SEED)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)
kf = KFold(n_splits=5, shuffle=True, random_state=C.SEED)

# %% [markdown]
# ## 3(a) Data audit
#
# ### 3(a.1) Parsing: structural "NA" categories versus genuinely missing values
#
# The documentation defines `NA` as a *category* for 14 attributes (e.g. `Alley = NA` means "no alley access",
# `PoolQC = NA` "no pool"), and `MasVnrType = None` means "no masonry veneer". pandas' default parser silently
# converts these strings into missing values. We therefore read the file so that **only empty cells are missing**.

# %%
naive = C.load_ames_raw(naive_na=True)
raw = C.load_ames_raw()
print("Shape:", raw.shape)
na_cmp = pd.DataFrame({"naive pandas NaN": naive.isna().sum(), "true blank cells": raw.isna().sum(),
                       "'NA'/'None' category": (raw == "NA").sum() + (raw == "None").sum()})
na_cmp = na_cmp[(na_cmp > 0).any(axis=1)].sort_values("naive pandas NaN", ascending=False)
display(na_cmp)
print(f"Naive parsing reports {int(naive.isna().sum().sum()):,} missing cells; "
      f"correct parsing reports {int(raw.isna().sum().sum()):,}.")
C.save_table(na_cmp.reset_index().rename(columns={"index": "variable"}), "q3_missing_parsing")

# %% [markdown]
# ### 3(a.2) Identifiers, anomalies, exact identities and the documented scope rule

# %%
df = C.ames_clean_names(raw).copy()
print("Duplicate rows:", int(df.duplicated().sum()), "| duplicate PIDs:", int(df["PID"].duplicated().sum()))
anom = {
    "GarageYrBlt > 2010 (after data collection ended)": int((df["GarageYrBlt"] > 2010).sum()),
    "GarageYrBlt > YrSold (incl. sales before completion)": int((df["GarageYrBlt"] > df["YrSold"]).sum()),
    "YearRemodAdd < YearBuilt": int((df["YearRemodAdd"] < df["YearBuilt"]).sum()),
    "YrSold < YearBuilt (sold before completion)": int((df["YrSold"] < df["YearBuilt"]).sum()),
    "GrLivArea > 4000 sq ft (documented unusual sales)": int((df["GrLivArea"] > 4000).sum()),
    "LotArea > 100,000 sq ft": int((df["LotArea"] > 100_000).sum()),
}
display(pd.Series(anom, name="rows").to_frame())
print("GarageYrBlt later than the sale:\n", df.loc[df["GarageYrBlt"] > df["YrSold"], ["PID", "YearBuilt", "GarageYrBlt", "YrSold", "SaleType"]])
ident = {
    "TotalBsmtSF == BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF":
        float(np.mean(np.isclose(df["TotalBsmtSF"], df["BsmtFinSF1"] + df["BsmtFinSF2"] + df["BsmtUnfSF"]))),
    "GrLivArea == 1stFlrSF + 2ndFlrSF + LowQualFinSF":
        float(np.mean(np.isclose(df["GrLivArea"], df["1stFlrSF"] + df["2ndFlrSF"] + df["LowQualFinSF"]))),
}
print("Share of rows satisfying exact identities:", ident)
near_const = {c: round(df[c].value_counts(normalize=True, dropna=False).iloc[0], 4)
              for c in df.columns if df[c].value_counts(normalize=True, dropna=False).iloc[0] > 0.98}
print("Near-constant predictors (top level > 98%):", near_const)

# %%
# The sales outside the documented scope are set aside before the split. They belong to no partition, so showing
# their prices later (next to the training partition only) reveals nothing about validation or test sales.
out_of_scope = df.loc[df["GrLivArea"] > 4000, ["GrLivArea", "SaleCondition", "SaleType", "SalePrice"]].copy()
print(f"Sales outside the documented scope (GrLivArea > 4000): {len(out_of_scope)}")

# %% [markdown]
# **Cleaning decisions (label-free, deterministic, identical for every partition):**
#
# 1. `Order` and `PID` are **identifiers** — dropped (a parcel ID can encode location/time and leak spurious
#    structure).
# 2. `GarageYrBlt = 2207` lies after the end of data collection (2010) and is impossible (almost certainly a typo
#    for 2007) → set to missing and imputed inside the pipeline. A garage year one year after the sale belongs to a
#    house sold before completion (`SaleType = New`) and is kept.
# 3. **Scope rule from the data documentation:** "remove any houses with more than 4000 square feet". It uses a
#    predictor only, is fixed a priori by the data author (not by our inspection of prices), and therefore defines
#    the population the model is valid for (≤ 4,000 sq ft; 5 sales removed: 3 partial sales of unfinished houses
#    and 2 very large houses).
# 4. Quality/condition ratings (`Ex > Gd > TA > Fa > Po`, `NA` = feature absent) are **ordinal** → mapped to
#    5..1 and 0 by a fixed dictionary (no learned statistics, so no leakage).
# 5. `MSSubClass` (dwelling-type code), `MoSold` and `YrSold` look numeric but are **nominal** → treated as categories.
# 6. Exact identities (`TotalBsmtSF` = sum of its three parts; `GrLivArea` = sum of floor areas) create
#    **perfect multicollinearity** for OLS; they are kept deliberately to study Ridge/Lasso behaviour in 3(d).

# %%
df = df.drop(columns=["Order", "PID"])
df.loc[df["GarageYrBlt"] > 2010, "GarageYrBlt"] = np.nan
df = df.loc[df["GrLivArea"] <= 4000].reset_index(drop=True)
for c in C.AMES_QUALITY_COLS:
    df[c] = df[c].map(C.AMES_QUALITY_MAP).astype(float)  # blank (true missing) stays NaN
for c in C.AMES_NOMINAL_NUMERIC:
    df[c] = df[c].astype("Int64").astype(str).replace("<NA>", np.nan)
y_all = df.pop("SalePrice").astype(float)
cat_cols = [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]
num_cols = [c for c in df.columns if c not in cat_cols]
for c in cat_cols:
    df[c] = df[c].astype("object")
print(f"Rows: {len(df):,} | numeric predictors: {len(num_cols)} | categorical predictors: {len(cat_cols)}")

# %% [markdown]
# ### 3(a.3) Leakage-safe partitions
#
# 60/20/20 train/validation/test split with `random_state=463`, **stratified on SalePrice deciles** so that the
# skewed price distribution is represented similarly in every partition (a continuous target cannot be stratified
# directly). The deciles only decide *which rows go where*; no statistic of the validation or test prices is used
# by any model or modelling decision.

# %%
strata = pd.qcut(y_all, 10, labels=False)
idx = np.arange(len(df))
dev_i, te_i = train_test_split(idx, test_size=0.20, random_state=C.SEED, stratify=strata)
tr_i, va_i = train_test_split(dev_i, test_size=0.25, random_state=C.SEED, stratify=strata.iloc[dev_i])
Xtr, ytr = df.iloc[tr_i], y_all.iloc[tr_i]
Xva, yva = df.iloc[va_i], y_all.iloc[va_i]
Xte, yte = df.iloc[te_i], y_all.iloc[te_i]
Xdev, ydev = df.iloc[np.sort(dev_i)], y_all.iloc[np.sort(dev_i)]
assert not (set(tr_i) & set(va_i)) and not (set(tr_i) & set(te_i)) and not (set(va_i) & set(te_i))
split_tab = pd.DataFrame({p: {"rows": len(v), "mean price": v.mean(), "median price": v.median(),
                              "sd": v.std(), "min": v.min(), "max": v.max()}
                          for p, v in [("training", ytr), ("validation", yva), ("test (sealed)", yte)]}).T
display(split_tab.round(0))
C.save_table(split_tab.reset_index().rename(columns={"index": "partition"}), "q3_split_sizes", float_fmt="{:,.0f}")

# %% [markdown]
# ### 3(a.4) Target distribution and the scope rule — training partition only

# %%
skew_raw, skew_log = stats.skew(ytr), stats.skew(np.log(ytr))
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].hist(ytr / 1000, bins=50, edgecolor="white"); axes[0].set_title(f"SalePrice (skew = {skew_raw:.2f})")
axes[0].set_xlabel("thousand USD")
axes[1].hist(np.log(ytr), bins=50, edgecolor="white", color="tab:green")
axes[1].set_title(f"log(SalePrice) (skew = {skew_log:.2f})"); axes[1].set_xlabel("log USD")
stats.probplot(np.log(ytr), dist="norm", plot=axes[2]); axes[2].set_title("Normal Q-Q plot of log(SalePrice)")
fig.suptitle(f"Training partition ({len(ytr):,} sales)", y=1.02)
fig.tight_layout()
C.savefig(fig, "q3_target_distribution")
plt.show()
print(ytr.describe().round(0))
print("Training sales below USD 40,000:", int((ytr < 40_000).sum()))

# %%
fig, ax = plt.subplots(figsize=(7, 4.2))
ax.scatter(Xtr["GrLivArea"], ytr / 1000, s=6, alpha=0.4, label="training partition (kept)")
ax.scatter(out_of_scope["GrLivArea"], out_of_scope["SalePrice"] / 1000, s=40, color="red", marker="x",
           label="GrLivArea > 4000 (outside scope; in no partition)")
for i, (_, r) in enumerate(out_of_scope.sort_values("GrLivArea").iterrows()):
    ax.annotate(r["SaleCondition"], (r["GrLivArea"], r["SalePrice"] / 1000), fontsize=7, xytext=(4, 4 if i % 2 == 0 else -11),
                textcoords="offset points")
ax.set_xlabel("above-ground living area (sq ft)"); ax.set_ylabel("sale price (thousand USD)")
ax.set_title("Ames: the five documented unusual sales and the training partition")
ax.legend(fontsize=8, loc="upper left")
C.savefig(fig, "q3_outlier_rule")
plt.show()

# %% [markdown]
# Prices are right-skewed (a long tail of expensive houses) with multiplicative variation: an error of USD 20k
# matters more on a USD 90k house than on a USD 500k house. All models are therefore trained on
# $\log(\text{SalePrice})$ through `TransformedTargetRegressor` (a fixed, non-learned transform), **but every metric
# is reported in US dollars after back-transformation**, so units are consistent across models. The decision uses the
# training partition only. The scatter shows why the documented scope rule matters: three of the five very large
# houses were partial sales of unfinished homes at a fraction of the price their size implies; they would dominate a
# squared-error fit.

# %% [markdown]
# ### 3(a.5) Missing data, high-correlation predictors and outliers — training partition only

# %%
miss_tr = pd.DataFrame({"missing (training)": Xtr.isna().sum(), "pct": (100 * Xtr.isna().mean()).round(2)})
miss_tr = miss_tr[miss_tr["missing (training)"] > 0].sort_values("pct", ascending=False)
display(miss_tr)
print("LotFrontage missing vs observed: median price",
      round(ytr[Xtr["LotFrontage"].isna()].median()), "vs", round(ytr[Xtr["LotFrontage"].notna()].median()))

corr = Xtr[num_cols].corr()
pairs = (corr.where(np.triu(np.ones(corr.shape, bool), k=1)).stack().rename("r").reset_index()
         .rename(columns={"level_0": "feature A", "level_1": "feature B"}))
pairs = pairs.loc[pairs["r"].abs() >= 0.75].sort_values("r", key=np.abs, ascending=False)
display(pairs.round(3))
C.save_table(pairs, "q3_high_corr_pairs", float_fmt="{:.3f}")
target_corr = Xtr[num_cols].corrwith(np.log(ytr)).sort_values(key=np.abs, ascending=False)
display(target_corr.head(12).round(3).to_frame("r with log(SalePrice)"))

top = target_corr.index[:12]
fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(Xtr[top].corr(), cmap="coolwarm", vmin=-1, vmax=1)
ax.set_xticks(range(len(top)), top, rotation=90, fontsize=8); ax.set_yticks(range(len(top)), top, fontsize=8)
for (i, j), v in np.ndenumerate(Xtr[top].corr().to_numpy()):
    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Correlations among the 12 predictors most correlated with log price (training)")
C.savefig(fig, "q3_correlation_heatmap")
plt.show()

# %%
z_simple = stats.linregress(np.log(Xtr["GrLivArea"]), np.log(ytr))
resid_simple = np.log(ytr) - (z_simple.intercept + z_simple.slope * np.log(Xtr["GrLivArea"]))
std_res = (resid_simple - resid_simple.mean()) / resid_simple.std()
out_tr = Xtr.loc[np.abs(std_res) > 3, ["Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "SaleCondition"]] \
    .assign(SalePrice=ytr[np.abs(std_res) > 3], std_resid=std_res[np.abs(std_res) > 3]).sort_values("std_resid")
print(f"Training sales with |standardised residual| > 3 from log-price ~ log-area: {len(out_tr)}")
display(out_tr.round(2))
q1_, q3_ = Xtr[num_cols].quantile(0.25), Xtr[num_cols].quantile(0.75)
iqr_out = ((Xtr[num_cols] < q1_ - 3 * (q3_ - q1_)) | (Xtr[num_cols] > q3_ + 3 * (q3_ - q1_))).sum()
display(iqr_out[iqr_out > 0].sort_values(ascending=False).head(10).to_frame("extreme (3 x IQR) values, training"))

# %% [markdown]
# **Audit summary.** Genuinely missing values are concentrated in `LotFrontage` (~17%; median imputation +
# missing indicator) and in garage/basement/veneer details (mostly structural: no garage → no garage year).
# Strong collinearity exists (`GarageCars`–`GarageArea`, `GrLivArea`–`TotRmsAbvGrd`, `TotalBsmtSF`–`1stFlrSF`,
# `YearBuilt`–`GarageYrBlt`) plus exact linear identities. Outliers relative to the size–price relation are
# dominated by **abnormal sales** (foreclosures, family sales) and very old/low-quality houses; they are *kept* in all
# partitions because they are legitimate market events a deployed model would face.
#
# ### 3(a.6) Preprocessing (fitted inside pipelines on training data only)

# %%
def make_reg_preprocessor(scale=True):
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler() if scale else "passthrough")])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                                             sparse_output=False))])
    return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])


def log_model(estimator, scale=True, inverse=np.exp):
    """Pipeline on log(SalePrice); predictions are returned in USD."""
    return TransformedTargetRegressor(regressor=Pipeline([("prep", make_reg_preprocessor(scale)),
                                                          ("model", estimator)]),
                                      func=np.log, inverse_func=inverse, check_inverse=False)


# Plausibility band for USD predictions, used ONLY in the complexity/learning-curve experiments of 3(c), where
# deliberately overfitted OLS models can predict log prices far outside any real value (exp() then overflows).
# Clipping to [cheapest/10, dearest*10] of the training prices keeps the USD metric finite; the number of clipped
# predictions is reported. The tuned models of 3(b), 3(d)-(f) use the plain exp().
LOG_LO, LOG_HI = float(np.log(ytr.min() / 10)), float(np.log(ytr.max() * 10))


def clipped_exp(z):
    return np.exp(np.clip(z, LOG_LO, LOG_HI))


n_feat = make_reg_preprocessor().fit(Xtr).get_feature_names_out().size
print("Design-matrix columns after preprocessing (fitted on training):", n_feat)


def reg_metrics(y_true, y_pred):
    return {"MAE (USD)": mean_absolute_error(y_true, y_pred), "RMSE (USD)": root_mean_squared_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred), "RMSLE": root_mean_squared_error(np.log(y_true), np.log(y_pred))}


def fmt_alpha(a):
    return f"{a:,.0f}" if a >= 100 else f"{a:.3g}"

# %% [markdown]
# ## 3(b) Models: dummy, OLS, Ridge, Lasso and non-linear regressors
#
# All models share the same preprocessing (scaling is inside the pipeline; trees do not need it but it is
# harmless) and the same 5-fold CV splitter on the training partition. Selection metric: **CV RMSE in USD**.

# %%
RIDGE_ALPHAS = np.logspace(-2, 4, 31)
LASSO_ALPHAS = np.logspace(-5, -0.5, 28)
SPACES = {
    "OLS": (log_model(LinearRegression()), {}),
    "Ridge": (log_model(Ridge()), {"regressor__model__alpha": RIDGE_ALPHAS}),
    "Lasso": (log_model(Lasso(max_iter=50_000, tol=1e-4)), {"regressor__model__alpha": LASSO_ALPHAS}),
    "Decision tree": (log_model(DecisionTreeRegressor(random_state=C.SEED), scale=False),
                      {"regressor__model__max_depth": [3, 4, 5, 6, 8, 10, 12, None],
                       "regressor__model__min_samples_leaf": [1, 5, 10, 20]}),
    "Random forest": (log_model(RandomForestRegressor(n_estimators=400, random_state=C.SEED, n_jobs=1), scale=False),
                      {"regressor__model__max_features": [0.2, 0.33, 0.5, 1.0],
                       "regressor__model__min_samples_leaf": [1, 3, 5]}),
    "Gradient boosting": (log_model(GradientBoostingRegressor(random_state=C.SEED, subsample=0.8), scale=False),
                          {"regressor__model__n_estimators": [300, 600, 1000, 2000],
                           "regressor__model__learning_rate": [0.01, 0.03, 0.1],
                           "regressor__model__max_depth": [2, 3, 4]}),
}
SCORING = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
reg_search, reg_rows = {}, []
dummy = DummyRegressor(strategy="mean")
d_cv = cross_validate(dummy, Xtr, ytr, cv=kf, scoring=SCORING)
reg_rows.append({"model": "Dummy (mean)", "best hyperparameters": "-", "CV RMSE": -d_cv["test_rmse"].mean(),
                 "CV RMSE sd": d_cv["test_rmse"].std(), "CV MAE": -d_cv["test_mae"].mean(), "CV R2": d_cv["test_r2"].mean()})
for name, (est, grid) in SPACES.items():
    gs = GridSearchCV(est, grid or {"regressor__model__fit_intercept": [True]}, scoring=SCORING, refit="rmse",
                      cv=kf, n_jobs=C.N_JOBS, return_train_score=True)
    with C.Timer() as t:
        gs.fit(Xtr, ytr)
    reg_search[name] = gs
    res = gs.cv_results_
    b = gs.best_index_
    reg_rows.append({"model": name,
                     "best hyperparameters": ", ".join(f"{k.split('__')[-1]}={v:.4g}" if isinstance(v, float) else f"{k.split('__')[-1]}={v}"
                                                       for k, v in gs.best_params_.items() if "fit_intercept" not in k) or "-",
                     "CV RMSE": -res["mean_test_rmse"][b], "CV RMSE sd": res["std_test_rmse"][b],
                     "CV MAE": -res["mean_test_mae"][b], "CV R2": res["mean_test_r2"][b]})
    print(f"{name:18s} CV RMSE = {-gs.best_score_:,.0f} USD  {gs.best_params_}  ({t.s:.1f}s)")
cv_reg = pd.DataFrame(reg_rows)
display(cv_reg.round(3))
C.save_table(cv_reg, "q3_cv_results", float_fmt="{:,.3f}",
             formatters={"CV RMSE": lambda v: f"{v:,.0f}", "CV RMSE sd": lambda v: f"{v:,.0f}",
                         "CV MAE": lambda v: f"{v:,.0f}", "CV R2": lambda v: f"{v:.4f}"},
             col_format="lp{5.5cm}rrrr")

# %% [markdown]
# ## 3(c) Underfitting and overfitting: complexity and learning curves
#
# Three complexity axes, each with training vs validation error:
# 1. **Decision-tree depth** (1–20, unlimited), with 5-fold CV mean ± 1 SE.
# 2. **Polynomial degree** (1–6) of six strong numeric predictors, fitted by unregularised OLS and by Ridge
#    (errors also reported on the log-price scale, which is always finite).
# 3. **Training-set size** (learning curves) for OLS, Ridge and Random Forest on all features.

# %%
depths = list(range(1, 21)) + [None]
d_rows = []
for d in depths:
    m = log_model(DecisionTreeRegressor(max_depth=d, random_state=C.SEED), scale=False)
    cvr = cross_validate(m, Xtr, ytr, cv=kf, scoring="neg_root_mean_squared_error", return_train_score=True, n_jobs=C.N_JOBS)
    m.fit(Xtr, ytr)
    d_rows.append({"depth": "None" if d is None else d,
                   "train RMSE": root_mean_squared_error(ytr, m.predict(Xtr)),
                   "validation RMSE": root_mean_squared_error(yva, m.predict(Xva)),
                   "CV RMSE": -cvr["test_score"].mean(), "CV SE": cvr["test_score"].std() / np.sqrt(5)})
depth_df = pd.DataFrame(d_rows)
display(depth_df.round(0))

POLY_FEATS = ["OverallQual", "GrLivArea", "TotalBsmtSF", "GarageCars", "YearBuilt", "LotArea"]
LOG_FEATS = ["GrLivArea", "TotalBsmtSF", "LotArea"]  # right-skewed areas: log1p limits leverage of huge lots


def poly_model(degree, estimator):
    pre = ColumnTransformer([
        ("log", Pipeline([("impute", SimpleImputer(strategy="median")), ("log1p", FunctionTransformer(np.log1p))]), LOG_FEATS),
        ("raw", SimpleImputer(strategy="median"), [f for f in POLY_FEATS if f not in LOG_FEATS])])
    pipe = Pipeline([("pre", pre), ("scale_in", StandardScaler()),
                     ("poly", PolynomialFeatures(degree, include_bias=False)),
                     ("scale", StandardScaler()), ("model", estimator)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=clipped_exp, check_inverse=False)


p_rows = []
log_ytr_, log_yva_ = np.log(ytr.to_numpy()), np.log(yva.to_numpy())
for deg in range(1, 7):
    for label, est in [("OLS", LinearRegression()), ("Ridge (alpha by GCV)", RidgeCV(alphas=np.logspace(-3, 5, 33)))]:
        m = poly_model(deg, est).fit(Xtr[POLY_FEATS], ytr)
        inner = m.regressor_.named_steps["model"]
        z_tr, z_va = m.regressor_.predict(Xtr[POLY_FEATS]), m.regressor_.predict(Xva[POLY_FEATS])  # log price
        p_rows.append({"degree": deg, "model": label,
                       "features": int(m.regressor_.named_steps["poly"].n_output_features_),
                       "alpha": float(getattr(inner, "alpha_", np.nan)),
                       "train RMSE": root_mean_squared_error(ytr, clipped_exp(z_tr)),
                       "validation RMSE": root_mean_squared_error(yva, clipped_exp(z_va)),
                       "train RMSE (log)": root_mean_squared_error(log_ytr_, z_tr),
                       "validation RMSE (log)": root_mean_squared_error(log_yva_, z_va),
                       "clipped val. predictions": int(np.sum((z_va < LOG_LO) | (z_va > LOG_HI)))})
poly_df = pd.DataFrame(p_rows)
display(poly_df.round(3))
log_fmt = lambda v: f"{v:.3f}" if v < 100 else f"{v:,.0f}"  # noqa: E731
C.save_table(poly_df, "q3_polynomial_complexity", float_fmt="{:,.0f}",
             formatters={"alpha": lambda v: "--" if np.isnan(v) else fmt_alpha(v),
                         "train RMSE (log)": log_fmt, "validation RMSE (log)": log_fmt,
                         "clipped val. predictions": lambda v: f"{int(v)}"})

# %%
sizes = np.linspace(0.1, 1.0, 8)
lc = {}
for label, est in [("OLS", log_model(LinearRegression(), inverse=clipped_exp)),
                   ("Ridge (tuned)", reg_search["Ridge"].best_estimator_),
                   ("Random forest (tuned)", reg_search["Random forest"].best_estimator_)]:
    n_tr, tr_s, cv_s = learning_curve(clone(est), Xtr, ytr, train_sizes=sizes, cv=kf,
                                      scoring="neg_root_mean_squared_error", n_jobs=C.N_JOBS, shuffle=True,
                                      random_state=C.SEED)
    lc[label] = (n_tr, -tr_s.mean(axis=1), -cv_s.mean(axis=1), cv_s.std(axis=1) / np.sqrt(5))
lc_tab = pd.DataFrame({"training rows": lc["OLS"][0]})
for label, (n_tr, trs, cvs, se) in lc.items():
    lc_tab[f"{label}: train"] = trs
    lc_tab[f"{label}: CV"] = cvs
display(lc_tab)
big_fmt = lambda v: f"{v:.1e}" if v > 1e7 else f"{v:,.0f}"  # noqa: E731
C.save_table(lc_tab, "q3_learning_curves", formatters={**{c: big_fmt for c in lc_tab.columns if c != "training rows"},
                                                      "training rows": lambda v: f"{int(v):,}"})

fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
xd = np.arange(len(depth_df))
axes[0].plot(xd, depth_df["train RMSE"] / 1000, "o-", label="training")
axes[0].plot(xd, depth_df["validation RMSE"] / 1000, "s-", label="validation")
axes[0].plot(xd, depth_df["CV RMSE"] / 1000, "^-", label="5-fold CV")
axes[0].fill_between(xd, (depth_df["CV RMSE"] - depth_df["CV SE"]) / 1000, (depth_df["CV RMSE"] + depth_df["CV SE"]) / 1000, alpha=0.2)
axes[0].set_xticks(xd[::2], depth_df["depth"].map(str)[::2]); axes[0].set_xlabel("max_depth")
axes[0].set_ylabel("RMSE (thousand USD)"); axes[0].set_title("Decision tree: depth"); axes[0].legend()
for label, g in poly_df.groupby("model"):
    line, = axes[1].plot(g["degree"], g["validation RMSE (log)"], "s-", label=f"{label}: validation")
    axes[1].plot(g["degree"], g["train RMSE (log)"], "o--", color=line.get_color(), label=f"{label}: training")
axes[1].set_yscale("log"); axes[1].set_xlabel("polynomial degree (6 numeric predictors)")
axes[1].set_ylabel("RMSE of log(SalePrice) (log axis)"); axes[1].set_title("Polynomial degree"); axes[1].legend(fontsize=8)
YCAP = 80
for label, (n_tr, trs, cvs, se) in lc.items():
    line, = axes[2].plot(n_tr, np.where(cvs / 1000 > YCAP, np.nan, cvs / 1000), "s-", label=f"{label}: CV")
    axes[2].plot(n_tr, np.where(trs / 1000 > YCAP, np.nan, trs / 1000), "o--", color=line.get_color(), alpha=0.7,
                 label=f"{label}: training")
    for n_, v in zip(n_tr, cvs / 1000):
        if np.isfinite(v) and v > YCAP:
            axes[2].annotate(f"{label} CV at n={n_}:\nRMSE {v * 1000:.1e} USD (off scale)", xy=(n_, YCAP), xytext=(n_ + 150, YCAP * 0.8),
                             arrowprops={"arrowstyle": "->"}, fontsize=7)
axes[2].set_ylim(0, YCAP); axes[2].set_xlabel("training examples"); axes[2].set_ylabel("RMSE (thousand USD)")
axes[2].set_title("Learning curves"); axes[2].legend(fontsize=7, loc="center right")
fig.tight_layout()
C.savefig(fig, "q3_complexity_curves")
plt.show()
C.save_table(depth_df, "q3_tree_depth_curve", float_fmt="{:,.0f}")

# %% [markdown]
# **Bias–variance interpretation.** Expected squared error decomposes into $\text{Bias}^2 + \text{Variance} +
# \sigma^2$. Shallow trees and low-degree polynomials have high training *and* validation error (**underfitting,
# high bias**). As depth or degree grows, training error keeps falling (a fully grown tree reaches almost zero
# training error) while validation error stops improving and then rises (**overfitting, high variance**): deep trees
# memorise individual training sales and high-degree OLS fits with hundreds of interaction terms extrapolate wildly
# for unusual validation houses (the log-price RMSE of OLS grows by orders of magnitude from degree 4 on, and many of
# its validation predictions fall outside any plausible price). Ridge on the *same* polynomial features, with its
# penalty chosen by generalised cross-validation on the training data, limits this damage by orders of magnitude:
# the penalty trades a little training fit (bias) for a large variance reduction. It cannot, however, stop
# high-degree terms from extrapolating for the few validation houses that lie outside the training range, so its
# validation error is also lowest at low degree: regularisation controls variance *within* a model class, but it is
# no substitute for choosing an adequate class. The learning curves show the same mechanism along the data axis: with fewer
# rows than its 270 columns, OLS is underdetermined and its predictions explode; its CV error falls steeply as data
# are added (variance), Ridge is stable already at small sizes, and the Random Forest keeps a large train–CV gap (low
# bias, residual variance).

# %% [markdown]
# ## 3(d) Ridge and Lasso: cross-validated regularisation, shrinkage, sparsity and correlated predictors

# %%
def alpha_curve(name):
    res = pd.DataFrame(reg_search[name].cv_results_)
    a = res["param_regressor__model__alpha"].astype(float)
    return a.to_numpy(), -res["mean_test_rmse"].to_numpy(), res["std_test_rmse"].to_numpy() / np.sqrt(5)


alpha_info = {}
for name in ["Ridge", "Lasso"]:
    a, m, se = alpha_curve(name)
    best = int(np.argmin(m))
    one_se = a[(m <= m[best] + se[best])].max()  # largest (simplest) alpha within 1 SE
    alpha_info[name] = {"alpha_min": a[best], "alpha_1se": one_se, "cv_rmse_min": m[best]}
print(alpha_info)

Z = make_reg_preprocessor().fit(Xtr)
feat_names = Z.get_feature_names_out()
Ztr = Z.transform(Xtr)
log_ytr = np.log(ytr.to_numpy())
coef_paths = {}
for name, est, alphas in [("Ridge", Ridge(), RIDGE_ALPHAS), ("Lasso", Lasso(max_iter=50_000, tol=1e-4), LASSO_ALPHAS)]:
    coefs = np.array([clone(est).set_params(alpha=a).fit(Ztr, log_ytr).coef_ for a in alphas])
    coef_paths[name] = (alphas, coefs)
ols_coef = LinearRegression().fit(Ztr, log_ytr).coef_

fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
for ax, name in zip(axes[:2], ["Ridge", "Lasso"]):
    a, m, se = alpha_curve(name)
    ax.plot(a, m / 1000, "o-", ms=3); ax.fill_between(a, (m - se) / 1000, (m + se) / 1000, alpha=0.2)
    ax.axvline(alpha_info[name]["alpha_min"], color="k", ls="--", label=f"min CV: alpha={alpha_info[name]['alpha_min']:.3g}")
    ax.axvline(alpha_info[name]["alpha_1se"], color="gray", ls=":", label=f"1-SE: alpha={alpha_info[name]['alpha_1se']:.3g}")
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("5-fold CV RMSE (thousand USD)")
    ax.set_title(f"{name}: cross-validated regularisation"); ax.legend(fontsize=8)
alphas, coefs = coef_paths["Lasso"]
axes[2].plot(alphas, (np.abs(coefs) > 1e-10).sum(axis=1), "o-", ms=3, label="Lasso")
axes[2].axhline(len(feat_names), color="tab:orange", ls="--", label=f"Ridge / OLS ({len(feat_names)} non-zero)")
axes[2].axvline(alpha_info["Lasso"]["alpha_min"], color="k", ls="--")
axes[2].set_xscale("log"); axes[2].set_xlabel("Lasso alpha"); axes[2].set_ylabel("non-zero coefficients")
axes[2].set_title("Sparsity"); axes[2].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q3_ridge_lasso_cv")
plt.show()

# %%
GROUPS = {"garage size": ["num__GarageCars", "num__GarageArea"],
          "living area": ["num__GrLivArea", "num__1stFlrSF", "num__2ndFlrSF", "num__TotRmsAbvGrd"],
          "basement area": ["num__TotalBsmtSF", "num__BsmtFinSF1", "num__BsmtUnfSF"],
          "age": ["num__YearBuilt", "num__GarageYrBlt", "num__YearRemodAdd"]}
show_feats = [f for g in GROUPS.values() for f in g]
fi = {f: i for i, f in enumerate(feat_names)}
ridge_best = Ridge(alpha=alpha_info["Ridge"]["alpha_min"]).fit(Ztr, log_ytr)
lasso_best = Lasso(alpha=alpha_info["Lasso"]["alpha_min"], max_iter=50_000, tol=1e-4).fit(Ztr, log_ytr)
coef_tab = pd.DataFrame({"group": [g for g, fs in GROUPS.items() for _ in fs],
                         "feature": [f.replace("num__", "") for f in show_feats],
                         "OLS": [ols_coef[fi[f]] for f in show_feats],
                         "Ridge": [ridge_best.coef_[fi[f]] for f in show_feats],
                         "Lasso": [lasso_best.coef_[fi[f]] for f in show_feats]})
display(coef_tab.round(4))

B = 200  # bootstrap resamples of the training rows (coefficient stability)


def _boot_coefs(seed):
    ii = np.random.default_rng(seed).integers(0, len(log_ytr), len(log_ytr))
    return (LinearRegression().fit(Ztr[ii], log_ytr[ii]).coef_,
            Ridge(alpha=alpha_info["Ridge"]["alpha_min"]).fit(Ztr[ii], log_ytr[ii]).coef_,
            Lasso(alpha=alpha_info["Lasso"]["alpha_min"], max_iter=50_000, tol=1e-4).fit(Ztr[ii], log_ytr[ii]).coef_)


out = Parallel(n_jobs=C.N_JOBS)(delayed(_boot_coefs)(C.SEED + b) for b in range(B))
boot = {"OLS": np.array([o[0] for o in out]), "Ridge": np.array([o[1] for o in out]),
        "Lasso": np.array([o[2] for o in out])}
stab = coef_tab[["group", "feature"]].copy()
for k in ["OLS", "Ridge", "Lasso"]:
    cols = [fi[f] for f in show_feats]
    stab[f"{k} boot sd"] = boot[k][:, cols].std(axis=0)
stab["Lasso selected (%)"] = 100 * (np.abs(boot["Lasso"][:, [fi[f] for f in show_feats]]) > 1e-10).mean(axis=0)
stab["OLS sign flips (%)"] = 100 * (np.sign(boot["OLS"][:, [fi[f] for f in show_feats]]) != np.sign(ols_coef[[fi[f] for f in show_feats]])).mean(axis=0)
coef_full = coef_tab.merge(stab, on=["group", "feature"])
display(coef_full.round(4))
C.save_table(coef_full, "q3_correlated_coefficients", float_fmt="{:.4f}",
             formatters={"Lasso selected (%)": lambda v: f"{v:.0f}", "OLS sign flips (%)": lambda v: f"{v:.0f}"})
nz_lasso = int((np.abs(lasso_best.coef_) > 1e-10).sum())
print(f"Lasso keeps {nz_lasso} of {len(feat_names)} coefficients at the CV-optimal alpha.")
print(f"L2 norm of coefficients: OLS {np.linalg.norm(ols_coef):.3f} | Ridge {np.linalg.norm(ridge_best.coef_):.3f} | "
      f"Lasso {np.linalg.norm(lasso_best.coef_):.3f}")

# %%
# Only standardised numeric predictors are drawn: their coefficients share one scale (log-price change per SD).
# The living-area group (GrLivArea = 1stFlrSF + 2ndFlrSF + LowQualFinSF exactly) is highlighted.
numeric_idx = [i for i, f in enumerate(feat_names) if f.startswith("num__") and "missingindicator" not in f]
LIVING = ["num__GrLivArea", "num__1stFlrSF", "num__2ndFlrSF"]
others = [i for i in sorted(numeric_idx, key=lambda i: -abs(ridge_best.coef_[i])) if feat_names[i] not in LIVING][:6]
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=False)
for ax, name in zip(axes, ["Ridge", "Lasso"]):
    alphas, coefs = coef_paths[name]
    for j in others:
        ax.plot(alphas, coefs[:, j], lw=1.2, label=feat_names[j].replace("num__", ""))
    for j in [fi[f] for f in LIVING]:
        ax.plot(alphas, coefs[:, j], lw=2.6, ls="--", label=f"{feat_names[j].replace('num__', '')} (exactly collinear group)")
    ax.axvline(alpha_info[name]["alpha_min"], color="k", ls=":")
    ax.set_xscale("log"); ax.set_xlabel("alpha"); ax.set_ylabel("standardised coefficient (log-price units)")
    ax.set_title(f"{name} coefficient paths")
axes[1].legend(fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
C.savefig(fig, "q3_coefficient_paths")
plt.show()

# %% [markdown]
# **Shrinkage vs sparsity.** Ridge's L2 penalty $\lambda\lVert\beta\rVert_2^2$ shrinks *all* coefficients smoothly
# towards zero but none becomes exactly zero (all 270 stay non-zero; the coefficient norm falls well below the OLS
# norm). Lasso's L1 penalty $\lambda\lVert\beta\rVert_1$ has a corner at zero and sets coefficients exactly to zero,
# so the number of non-zero terms falls as alpha grows (sparsity panel); at the CV-optimal alpha it keeps fewer than
# half of the columns.
#
# **Correlated predictors (bootstrap table).** `GrLivArea` is *exactly* `1stFlrSF + 2ndFlrSF + LowQualFinSF`, so
# OLS cannot identify separate effects; scikit-learn returns the minimum-norm least-squares solution, which spreads the
# weight over the identity's members. For merely correlated pairs (`GarageCars`/`GarageArea`,
# `GrLivArea`/`TotRmsAbvGrd`) the weaker OLS coefficient changes **sign** in a large share of bootstrap resamples, and
# OLS coefficients have the largest bootstrap standard deviations. Ridge spreads the shared signal over the group with
# similar, smaller weights and the smallest bootstrap spread (grouping effect). Lasso instead concentrates the signal
# on one representative — `GrLivArea` gets a much larger coefficient while `2ndFlrSF` is dropped in most resamples —
# and which members survive changes from resample to resample: its *selection* is unstable even when its
# *predictions* are good. Coefficients of correlated features must therefore not be read as independent effects.

# %% [markdown]
# ## 3(e) Validation metrics, prediction/residual plots and large residuals

# %%
val_rows, val_pred = [], {}
dummy.fit(Xtr, ytr)
val_pred["Dummy (mean)"] = dummy.predict(Xva)
for name, gs in reg_search.items():
    val_pred[name] = gs.best_estimator_.predict(Xva)
for name, p in val_pred.items():
    val_rows.append({"model": name, **reg_metrics(yva, p)})
val_reg = pd.DataFrame(val_rows)
display(val_reg.round(4))
C.save_table(val_reg, "q3_validation_metrics", float_fmt="{:.4f}",
             formatters={"MAE (USD)": lambda v: f"{v:,.0f}", "RMSE (USD)": lambda v: f"{v:,.0f}"})
best_reg = cv_reg.iloc[1:].sort_values("CV RMSE").iloc[0]["model"]
print("Best regression model by CV RMSE (training-side selection):", best_reg)
print(f"Median validation price: {yva.median():,.0f} USD")

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for row, name in enumerate(["Ridge", best_reg] if best_reg != "Ridge" else ["Ridge", "Random forest"]):
    p = val_pred[name]
    axes[row, 0].scatter(yva / 1000, p / 1000, s=8, alpha=0.5)
    lim = [min(yva.min(), p.min()) / 1000, max(yva.max(), p.max()) / 1000]
    axes[row, 0].plot(lim, lim, "k--", lw=1)
    axes[row, 0].set_xlabel("actual price (thousand USD)"); axes[row, 0].set_ylabel("predicted (thousand USD)")
    axes[row, 0].set_title(f"{name}: predicted vs actual (validation)")
    res = yva - p
    axes[row, 1].scatter(p / 1000, res / 1000, s=8, alpha=0.5)
    axes[row, 1].axhline(0, color="k", ls="--", lw=1)
    top5 = np.argsort(-np.abs(res.to_numpy()))[:10]
    axes[row, 1].scatter(p[top5] / 1000, res.iloc[top5] / 1000, s=40, facecolors="none", edgecolors="red",
                         label="10 largest |residuals|")
    axes[row, 1].set_xlabel("predicted price (thousand USD)"); axes[row, 1].set_ylabel("residual = actual - predicted")
    axes[row, 1].set_title(f"{name}: residuals vs predictions"); axes[row, 1].legend()
fig.tight_layout()
C.savefig(fig, "q3_pred_and_residuals")
plt.show()

# %%
res_best = yva - val_pred[best_reg]
order = np.argsort(-np.abs(res_best.to_numpy()))[:10]
cols = ["Neighborhood", "OverallQual", "OverallCond", "GrLivArea", "TotalBsmtSF", "YearBuilt", "YearRemodAdd",
        "SaleType", "SaleCondition", "MSZoning", "LotArea"]
big_res = Xva.iloc[order][cols].copy()
big_res["SaleType"] = big_res["SaleType"].str.strip()  # raw file pads "WD " with a space
big_res["actual"] = yva.iloc[order].to_numpy()
big_res["predicted"] = val_pred[best_reg][order]
big_res["residual"] = big_res["actual"] - big_res["predicted"]
big_res["% error"] = 100 * big_res["residual"] / big_res["actual"]
display(big_res.round(0))
C.save_table(big_res.rename(columns={"OverallQual": "Qual", "OverallCond": "Cond", "GrLivArea": "LivArea",
                                     "TotalBsmtSF": "BsmtSF", "YearBuilt": "Built", "YearRemodAdd": "Remod",
                                     "SaleCondition": "SaleCond", "MSZoning": "Zone"}),
             "q3_large_residuals", float_fmt="{:,.0f}",
             formatters={"% error": lambda v: f"{v:.1f}", "Built": lambda v: f"{int(v)}", "Remod": lambda v: f"{int(v)}"})

grp = pd.DataFrame({"SaleCondition": Xva["SaleCondition"], "abs % error": 100 * np.abs(res_best) / yva,
                    "residual": res_best})
by_cond = grp.groupby("SaleCondition").agg(rows=("residual", "size"), mean_residual=("residual", "mean"),
                                           median_abs_pct_error=("abs % error", "median"))
display(by_cond.round(1))
qbin = pd.qcut(val_pred[best_reg], 5, labels=["Q1 (cheapest)", "Q2", "Q3", "Q4", "Q5 (most expensive)"])
by_q = pd.DataFrame({"pred quintile": qbin, "residual": res_best.to_numpy(),
                     "abs % error": (100 * np.abs(res_best) / yva).to_numpy()}).groupby("pred quintile", observed=True) \
    .agg(mean_residual=("residual", "mean"), sd_residual=("residual", "std"), median_abs_pct_error=("abs % error", "median"))
display(by_q.round(1))
nice = {"mean_residual": "mean residual (USD)", "sd_residual": "sd of residuals (USD)",
        "median_abs_pct_error": "median |error| (%)"}
C.save_table(by_cond.reset_index().rename(columns=nice), "q3_residual_by_salecondition", float_fmt="{:,.0f}",
             formatters={"median |error| (%)": lambda v: f"{v:.1f}"})
C.save_table(by_q.reset_index().rename(columns=nice), "q3_residual_by_quintile", float_fmt="{:,.0f}",
             formatters={"median |error| (%)": lambda v: f"{v:.1f}"})

# %% [markdown]
# **Interpreting the metrics.** MAE is the typical absolute error in dollars; RMSE (also in dollars) squares errors
# before averaging and therefore weighs the few large misses heavily — an RMSE well above the MAE signals a
# heavy-tailed error distribution. $R^2$ is unit-free: the share of validation price variance explained relative to
# predicting the validation mean.
#
# **Residual patterns.** (i) The spread of USD residuals grows with predicted price (heteroscedasticity), which is
# expected for a multiplicative price process and is why the log-target model is appropriate; percentage errors are
# roughly constant across quintiles. (ii) The largest misses are concentrated in **abnormal or partial sales** and
# in houses whose quality/condition or age is unusual for their size: the predictors describe the *house*, but the
# price also reflects the *transaction* (foreclosure discounts, new-construction premiums). (iii) No strong curvature
# remains in residuals vs predictions, so the main remaining error is not a missing global non-linearity but
# idiosyncratic sale circumstances — suggesting sale-condition-specific modelling or excluding non-arm's-length
# sales when the goal is market value.

# %% [markdown]
# ## 3(f) One-time test evaluation of the frozen regression candidates
#
# Hyperparameters are frozen (table in 3b). Each candidate is refitted on training + validation and evaluated
# **once** on the sealed test partition. The selection (lowest CV RMSE) was made before this cell.

# %%
test_rows, test_preds = [], {}
dummy_final = DummyRegressor(strategy="mean").fit(Xdev, ydev)
test_preds["Dummy (mean)"] = dummy_final.predict(Xte)
for name, gs in reg_search.items():
    final = clone(gs.best_estimator_).fit(Xdev, ydev)
    test_preds[name] = final.predict(Xte)
for name, pred in test_preds.items():
    test_rows.append({"model": name, **reg_metrics(yte, pred)})
test_reg = pd.DataFrame(test_rows)
display(test_reg.round(4))
test_tab = test_reg.assign(model=test_reg["model"].where(test_reg["model"] != best_reg, best_reg + " (selected by CV)"))
C.save_table(test_tab, "q3_test_metrics", float_fmt="{:.4f}",
             formatters={"MAE (USD)": lambda v: f"{v:,.0f}", "RMSE (USD)": lambda v: f"{v:,.0f}"})

# %% [markdown]
# **Uncertainty of the test metrics.** With 585 test houses, how different must two RMSEs be before the difference
# means anything? A paired bootstrap over test houses (the sampling unit is a sale; B = 2,000; the *same* resampled
# houses for every model) gives a 95% percentile interval for each model's RMSE and for its difference from the frozen
# selection. This describes the uncertainty of the one-time evaluation; it is not used to change the selection.

# %%
B_TEST = 2000
rng_t = np.random.default_rng(C.SEED)
boot_idx = rng_t.integers(0, len(yte), size=(B_TEST, len(yte)))
yte_np = yte.to_numpy()
boot_rmse = {n: np.sqrt(((yte_np - pr)[boot_idx] ** 2).mean(axis=1)) for n, pr in test_preds.items()}
boot_rows = []
for n in test_preds:
    b, d = boot_rmse[n], boot_rmse[n] - boot_rmse[best_reg]
    point = root_mean_squared_error(yte, test_preds[n])
    boot_rows.append({"model": n + (" (selected)" if n == best_reg else ""), "test RMSE (USD)": point,
                      "95% interval": f"[{np.percentile(b, 2.5):,.0f}, {np.percentile(b, 97.5):,.0f}]",
                      "difference to selected": point - root_mean_squared_error(yte, test_preds[best_reg]),
                      "95% interval of difference": "--" if n == best_reg else
                      f"[{np.percentile(d, 2.5):,.0f}, {np.percentile(d, 97.5):,.0f}]",
                      "resamples better than selected (%)": float(100 * np.mean(d < 0))})
test_boot = pd.DataFrame(boot_rows)
display(test_boot)
C.save_table(test_boot, "q3_test_bootstrap", float_fmt="{:,.0f}",
             formatters={"resamples better than selected (%)": lambda v: f"{v:.1f}"})
frozen = {n: {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in gs.best_params_.items()}
          for n, gs in reg_search.items()}
C.save_json({"frozen": frozen, "selected": best_reg, "alpha_info": alpha_info}, C.MODEL_DIR / "q3_frozen_regression.json")

vr = val_reg.set_index("model"); tr_ = test_reg.set_index("model")
macros = {"AmesRawN": C.fmt_int(len(raw)), "AmesN": C.fmt_int(len(df)), "AmesTrainN": C.fmt_int(len(tr_i)),
          "AmesValN": C.fmt_int(len(va_i)), "AmesTestN": C.fmt_int(len(te_i)), "AmesFeatN": str(n_feat),
          "AmesNumN": str(len(num_cols)), "AmesCatN": str(len(cat_cols)),
          "AmesNaiveNA": C.fmt_int(naive.isna().sum().sum()), "AmesTrueNA": C.fmt_int(raw.isna().sum().sum()),
          "SkewRaw": f"{skew_raw:.2f}", "SkewLog": f"{skew_log:.2f}".replace("-", "−"), "BestReg": best_reg,
          "RidgeAlpha": fmt_alpha(alpha_info["Ridge"]["alpha_min"]), "LassoAlpha": fmt_alpha(alpha_info["Lasso"]["alpha_min"]),
          "RidgeAlphaSE": fmt_alpha(alpha_info["Ridge"]["alpha_1se"]), "LassoAlphaSE": fmt_alpha(alpha_info["Lasso"]["alpha_1se"]),
          "LassoNZ": str(nz_lasso), "ValMedianPrice": f"{yva.median():,.0f}", "QthreeTestB": f"{B_TEST:,}", "AmesDevN": C.fmt_int(len(dev_i))}
tb = test_boot.assign(model=test_boot["model"].str.replace(" (selected)", "", regex=False)).set_index("model")
for key, name in [("Ridge", "Ridge"), ("Lasso", "Lasso"), ("GB", "Gradient boosting"), ("OLS", "OLS"), ("RF", "Random forest")]:
    macros[f"TestBoot{key}CI"] = tb.loc[name, "95% interval"].replace("-", "−")
    diff_ci = tb.loc[name, "95% interval of difference"]
    macros[f"TestBoot{key}Diff"] = diff_ci if diff_ci == "--" else diff_ci.replace("-", "−")
    macros[f"TestBoot{key}Better"] = f"{tb.loc[name, 'resamples better than selected (%)']:.0f}"
for key, name in [("Dummy", "Dummy (mean)"), ("OLS", "OLS"), ("Ridge", "Ridge"), ("Lasso", "Lasso"),
                  ("Tree", "Decision tree"), ("RF", "Random forest"), ("GB", "Gradient boosting")]:
    macros[f"Val{key}MAE"] = f"{vr.loc[name, 'MAE (USD)']:,.0f}"
    macros[f"Val{key}RMSE"] = f"{vr.loc[name, 'RMSE (USD)']:,.0f}"
    macros[f"Val{key}Rsq"] = f"{vr.loc[name, 'R2']:.3f}"
    macros[f"Test{key}RMSE"] = f"{tr_.loc[name, 'RMSE (USD)']:,.0f}"
    macros[f"Test{key}Rsq"] = f"{tr_.loc[name, 'R2']:.3f}"
cvr = cv_reg.set_index("model")
for key, name in [("Dummy", "Dummy (mean)"), ("OLS", "OLS"), ("Ridge", "Ridge"), ("Lasso", "Lasso"),
                  ("Tree", "Decision tree"), ("RF", "Random forest"), ("GB", "Gradient boosting")]:
    macros[f"CV{key}RMSE"] = f"{cvr.loc[name, 'CV RMSE']:,.0f}"
    macros[f"CV{key}RMSEsd"] = f"{cvr.loc[name, 'CV RMSE sd']:,.0f}"
num_words = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}
for _, r in poly_df.iterrows():
    fam, deg = ("OLS" if r["model"] == "OLS" else "Ridge"), num_words[int(r["degree"])]
    v = float(r["validation RMSE (log)"])
    macros[f"Poly{fam}Log{deg}"] = f"{v:.3f}" if v < 100 else f"{v:,.0f}"
    macros[f"Poly{fam}Clip{deg}"] = str(int(r["clipped val. predictions"]))
    macros[f"Poly{fam}TrainLog{deg}"] = f"{float(r['train RMSE (log)']):.3f}"
d_best = depth_df.loc[depth_df["CV RMSE"].astype(float).idxmin()]
macros.update({"TreeDepthBest": "unlimited" if pd.isna(d_best["depth"]) else str(int(float(d_best["depth"]))), "TreeDepthBestCV": f"{float(d_best['CV RMSE']):,.0f}",
               "TreeFullTrainRMSE": f"{float(depth_df.iloc[-1]['train RMSE']):,.0f}",
               "TreeFullValRMSE": f"{float(depth_df.iloc[-1]['validation RMSE']):,.0f}"})
lc_first, lc_last = lc_tab.iloc[0], lc_tab.iloc[-1]
macros.update({"LCRowsMin": f"{int(lc_first['training rows']):,}", "LCRowsMax": f"{int(lc_last['training rows']):,}",
               "LCOLSSmall": f"{lc_first['OLS: CV']:,.0f}", "LCOLSLarge": f"{lc_last['OLS: CV']:,.0f}",
               "LCRidgeSmall": f"{lc_first['Ridge (tuned): CV']:,.0f}", "LCRidgeLarge": f"{lc_last['Ridge (tuned): CV']:,.0f}",
               "LCRFSmall": f"{lc_first['Random forest (tuned): CV']:,.0f}",
               "LCRFLarge": f"{lc_last['Random forest (tuned): CV']:,.0f}",
               "LCRFTrainLarge": f"{lc_last['Random forest (tuned): train']:,.0f}"})
cf = coef_full.set_index("feature")
macros.update({"FlipGarageArea": f"{cf.loc['GarageArea', 'OLS sign flips (%)']:.0f}",
               "FlipTotRms": f"{cf.loc['TotRmsAbvGrd', 'OLS sign flips (%)']:.0f}",
               "OLSGrLiv": f"{cf.loc['GrLivArea', 'OLS']:.3f}", "RidgeGrLiv": f"{cf.loc['GrLivArea', 'Ridge']:.3f}",
               "LassoGrLiv": f"{cf.loc['GrLivArea', 'Lasso']:.3f}",
               "LassoSelSecondFlr": f"{cf.loc['2ndFlrSF', 'Lasso selected (%)']:.0f}",
               "LassoSelFirstFlr": f"{cf.loc['1stFlrSF', 'Lasso selected (%)']:.0f}"})
for cond in ["Abnorml", "Family", "Normal", "Partial", "Alloca"]:
    if cond in by_cond.index:
        macros[f"Res{cond}N"] = str(int(by_cond.loc[cond, "rows"]))
        macros[f"Res{cond}Mean"] = f"{by_cond.loc[cond, 'mean_residual']:,.0f}".replace("-", "−")
        macros[f"Res{cond}Pct"] = f"{by_cond.loc[cond, 'median_abs_pct_error']:.1f}"
macros.update({"ResSdQone": f"{by_q['sd_residual'].iloc[0]:,.0f}", "ResSdQfive": f"{by_q['sd_residual'].iloc[-1]:,.0f}",
               "ResPctQone": f"{by_q['median_abs_pct_error'].iloc[0]:.1f}",
               "ResPctQfive": f"{by_q['median_abs_pct_error'].iloc[-1]:.1f}",
               "ResPctQthree": f"{by_q['median_abs_pct_error'].iloc[2]:.1f}"})
sc_out = out_tr["SaleCondition"].astype(str).str.strip()
macros.update({"LotFrontMissPct": f"{100 * Xtr['LotFrontage'].isna().mean():.1f}",
               "AmesOutN": str(len(out_tr)), "AmesOutNonNormalN": str(int((sc_out != "Normal").sum())),
               "AmesOutLowN": str(int((out_tr["std_resid"] < 0).sum())),
               "AmesOutLowNonNormalN": str(int(((out_tr["std_resid"] < 0) & (sc_out != "Normal")).sum()))})
C.write_macros(macros, "q3_macros")
print("Question 3 complete.")
