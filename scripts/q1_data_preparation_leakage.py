# %% [markdown]
# # CENG 463 — Take-Home Midterm | Question 1
# ## Data Preparation, Leakage, and Experimental Design
#
# **Dataset:** Adult Census Income (UCI Machine Learning Repository; OpenML `data_id=1590`).
# **Objective:** show that a trustworthy result begins with a correct data pipeline and evaluation protocol.
#
# **Lecture anchors:** Lecture 2 (instances, features, targets; training/validation/test; cross-validation;
# ZeroR baseline; confusion-matrix metrics), Lab 02–03 (pipelines fitted on training data only),
# Lab 04 (scaling, one-hot encoding, deliberate-leakage mini-lab), Lab 05 (train/validation/test separation,
# the duplication fallacy).
#
# | Part | What is produced |
# |---|---|
# | 1(a) | dataset description, missing values, duplicates, anomalies, problematic predictors |
# | 1(b) | fixed stratified 60/20/20 split + random-vs-stratified deviation study |
# | 1(c) | leakage-safe `ColumnTransformer` pipelines per model family + scaling evidence |
# | 1(d) | controlled leakage demonstration (explicitly labelled **INVALID** procedures) |
# | 1(e) | dataset audit table, protocol diagram, failure modes with evidence |
#
# > **Protocol rule.** Label-free checks that are needed to *design* the split (types, missing counts,
# > duplicates, ranges) use all rows. Every **target-dependent** analysis is computed on the
# > **training partition only**. The **test partition is sealed** until Question 5(e).

# %% [markdown]
# ## 0. Setup and reproducibility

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
from matplotlib.patches import FancyBboxPatch
from IPython.display import display
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score

import ceng463_common as C
from sklearn.exceptions import ConvergenceWarning

# The unscaled logistic regression in 1(c) is *expected* not to converge; we record this in a table
# column instead of printing the same warning for every fold.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
C.set_plot_style()
np.random.seed(C.SEED)
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 30)
print("Seed:", C.SEED, "| parallel workers:", C.N_JOBS)
print({k: v for k, v in C.collect_environment().items() if k in ["python", "numpy", "pandas", "sklearn"]})

# %% [markdown]
# ## 1(a) Dataset: domain, target, feature types, size and class distribution
#
# The Adult data were extracted by Barry Becker from the **1994 U.S. Census** (Current Population
# Survey) database (Kohavi, 1996). Each **instance is one adult person**; the **target** is whether the
# person's annual income exceeds **USD 50,000** (`>50K`) — a binary classification task. OpenML 1590 merges
# the original UCI `adult.data` and `adult.test` files (48,842 rows); missing entries (`?` in UCI) are
# already empty cells.

# %%
raw = C.load_adult_raw()
print("Raw shape:", raw.shape)
display(raw.head())
raw_types = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "n_unique": raw.nunique(),
    "n_missing": raw.isna().sum(),
    "pct_missing": (100 * raw.isna().mean()).round(2),
})
display(raw_types)

# %%
cls_counts = raw["class"].value_counts()
cls_share = raw["class"].value_counts(normalize=True)
display(pd.DataFrame({"count": cls_counts, "share": cls_share.round(4)}))
print(f"Imbalance ratio (majority/minority): {cls_counts.max() / cls_counts.min():.2f}")
print(f"ZeroR (majority-class) accuracy would be {cls_share.max():.4f} with 0 recall for '>50K'.")

# %% [markdown]
# **Feature types.** Six numeric attributes — `age`, `fnlwgt` (census sampling weight), `education-num`
# (ordinal code of schooling), `capital-gain`, `capital-loss`, `hours-per-week` — and eight nominal attributes —
# `workclass`, `education`, `marital-status`, `occupation`, `relationship`, `race`, `sex`, `native-country`.
#
# ### 1(a.1) Missing values

# %%
miss = raw.isna()
miss_tab = pd.DataFrame({"n_missing": miss.sum(), "pct": (100 * miss.mean()).round(2)})
display(miss_tab[miss_tab.n_missing > 0])
pattern = miss[["workclass", "occupation", "native-country"]].value_counts().rename("rows").reset_index()
display(pattern)
both = int((miss["workclass"] & miss["occupation"]).sum())
occ_only = raw.loc[miss["occupation"] & ~miss["workclass"], "workclass"].value_counts()
print(f"Rows missing BOTH workclass and occupation: {both}")
print("Rows missing occupation but not workclass ->", occ_only.to_dict())
print("Rows with at least one missing value:", int(miss.any(axis=1).sum()),
      f"({100 * miss.any(axis=1).mean():.2f}%)")

# %% [markdown]
# Missingness is **structured**, not random: `workclass` and `occupation` are missing together, and the
# 10 rows missing only `occupation` are exactly the `Never-worked` people (occupation is *not applicable*).
# Whether missingness carries target information is a **target-dependent** question, so it is answered
# below on the training partition only (after the split is fixed).
#
# ### 1(a.2) Duplicates

# %%
dup_mask = raw.duplicated(keep=False)
n_dup_extra = int(raw.duplicated(keep="first").sum())
feat_cols_raw = [c for c in raw.columns if c != "class"]
conflict = raw.groupby(feat_cols_raw, dropna=False)["class"].nunique()
n_conflict_groups = int((conflict > 1).sum())
print(f"Exact duplicate rows (incl. target): {int(dup_mask.sum())} rows in "
      f"{raw[dup_mask].drop_duplicates().shape[0]} groups -> {n_dup_extra} redundant copies")
print(f"Identical feature vectors with CONFLICTING labels: {n_conflict_groups} groups")
display(raw[dup_mask].sort_values(feat_cols_raw).head(6))

# %% [markdown]
# Because `fnlwgt` is a six-digit sampling weight, exact repeats of the full 14-attribute record are
# very unlikely to be distinct people; they behave like **repeated records**. Lab 05's *duplication fallacy*
# applies: copies that fall on both sides of a split let a model be scored on records it has memorised.
# **Decision:** remove the 52 redundant copies *before* splitting (keep the first occurrence).
#
# ### 1(a.3) Anomalous values

# %%
num_raw = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
desc = raw[num_raw].describe(percentiles=[0.01, 0.5, 0.99]).T
desc["share_zero"] = (raw[num_raw] == 0).mean().round(4)
q1, q3 = raw[num_raw].quantile(0.25), raw[num_raw].quantile(0.75)
iqr = q3 - q1
desc["n_iqr_outliers"] = ((raw[num_raw] < q1 - 1.5 * iqr) | (raw[num_raw] > q3 + 1.5 * iqr)).sum()
display(desc.round(2))
anomalies = {
    "capital-gain == 99,999 (top-coding sentinel)": int((raw["capital-gain"] == 99999).sum()),
    "age == 90 (top-coded maximum)": int((raw["age"] == 90).sum()),
    "hours-per-week == 99 (top-coded maximum)": int((raw["hours-per-week"] == 99).sum()),
    "hours-per-week <= 2": int((raw["hours-per-week"] <= 2).sum()),
    "capital-gain > 0 AND capital-loss > 0": int(((raw["capital-gain"] > 0) & (raw["capital-loss"] > 0)).sum()),
    "workclass = Never-worked": int((raw["workclass"] == "Never-worked").sum()),
    "native-country categories with < 30 rows": int((raw["native-country"].value_counts() < 30).sum()),
    "native-country singleton categories": int((raw["native-country"].value_counts() == 1).sum()),
}
anom_df = pd.Series(anomalies, name="count").to_frame()
display(anom_df)
gain_top = raw.loc[raw["capital-gain"] > 0, "capital-gain"].value_counts().head(5)
print("Most frequent non-zero capital-gain values:", gain_top.to_dict())

# %%
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for ax, col in zip(axes.ravel(), num_raw):
    vals = raw[col]
    if col in ["capital-gain", "capital-loss"]:
        ax.hist(vals[vals > 0], bins=40, color="tab:blue", edgecolor="white")
        ax.set_title(f"{col} (non-zero only; {100 * (vals == 0).mean():.1f}% zeros)")
    else:
        ax.hist(vals, bins=40, color="tab:blue", edgecolor="white")
        ax.set_title(col)
    ax.set_ylabel("rows")
fig.suptitle("Adult: numeric attribute distributions (all rows; label-free)")
fig.tight_layout()
C.savefig(fig, "q1_numeric_distributions")
plt.show()

# %% [markdown]
# **Anomalies.** `capital-gain = 99,999` is a top-coding sentinel (a cap, not a measured amount), `age = 90`
# and `hours-per-week = 99` are also caps; both capital variables are zero for >90% of people and therefore
# produce thousands of "IQR outliers" that are *legitimate* values. Capital gain and loss are never both
# non-zero (a net-amount coding). These values are kept — removing them would delete the most informative
# high-income cases — but they motivate scaling/representation choices (Q1c) and robust tree models (Q4).
#
# ### 1(a.4) Potentially problematic predictors

# %%
edu_map = raw.groupby("education")["education-num"].nunique()
print("education -> education-num is one-to-one:", bool((edu_map == 1).all()),
      "| levels:", raw["education"].nunique(), "| codes:", raw["education-num"].nunique())
display(pd.crosstab(raw["relationship"], raw["sex"]))
print("relationship = Husband/Wife but marital-status != Married-civ-spouse/AF-spouse:",
      int((raw["relationship"].isin(["Husband", "Wife"]) &
           ~raw["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])).sum()))
print("native-country = United-States share:", round((raw["native-country"] == "United-States").mean(), 4))

# %% [markdown]
# * **`education` vs `education-num`** — a deterministic one-to-one relabelling (16 levels ↔ 16 codes).
#   Keeping both double-counts the same evidence (e.g. Naive Bayes would multiply it twice).
#   **Decision:** drop `education`, keep the ordinal `education_num`.
# * **`relationship` ↔ `sex` ↔ `marital-status`** — `Husband` is always male and `Wife` always female, and both
#   imply a married status: strongly redundant predictors (relevant to feature-importance pitfalls, Q4e).
# * **`fnlwgt`** — a census *sampling weight* (how many people the record represents), not a property of the
#   person; high-cardinality continuous noise for most models and range ~10^4–10^6, so it dominates unscaled
#   Euclidean distances. Kept (standard benchmark practice) but flagged; used as a control in Q4e.
# * **`sex`, `race`, `native-country`** — protected/sensitive attributes; a model can reproduce historical
#   pay gaps. Kept for the predictive study, flagged for fairness review (subgroup errors in Q2d).
# * **`native-country`** — 41 levels, many with < 30 rows and singletons: unseen categories will appear in
#   validation/test folds, so the encoder must handle unknown categories.
# * **`capital-gain` / `capital-loss`** — extremely zero-inflated and heavy-tailed, near-deterministic for large
#   values; strong but brittle predictors (relevant for k-NN scaling and Naive Bayes discretisation).

# %% [markdown]
# ## 1(b) Partitions: train / validation / test (stratified, fixed seed)
#
# **Design.** After removing exact duplicates, the data are split **60/20/20** with `stratify=y` and
# `random_state=463`:
#
# * **Training (60%)** — all fitting; hyperparameters are chosen by **stratified 5-fold CV inside training**.
# * **Validation (20%)** — never used for tuning; used to compare tuned models, error analysis (Q2e),
#   permutation importance (Q4e), robustness (Q5b) and paired bootstrap (Q5c).
# * **Test (20%)** — sealed; evaluated once in Q5(e).
#
# With ~9,760 rows, the validation/test accuracy standard error is about
# $\sqrt{0.85\cdot0.15/9758}\approx0.0036$, small enough for model comparison; 5-fold CV inside training
# provides variance estimates for tuning.

# %%
X, y, prep_info = C.prepare_adult(raw)
parts = C.adult_split(X, y)
print(prep_info)
split_rows = []
for name in ["train", "val", "test"]:
    yy = y.loc[parts[name]]
    split_rows.append({"partition": {"train": "Training", "val": "Validation", "test": "Test (sealed)"}[name],
                       "rows": len(yy), "share of data": len(yy) / len(y),
                       "n >50K": int(yy.sum()), "rate >50K": yy.mean()})
split_rows.append({"partition": "All (deduplicated)", "rows": len(y), "share of data": 1.0,
                   "n >50K": int(y.sum()), "rate >50K": y.mean()})
split_df = pd.DataFrame(split_rows)
display(split_df.round(4))
C.save_table(split_df, "q1_split_sizes", float_fmt="{:.4f}")
pd.concat([pd.DataFrame({"row_id": v, "partition": k}) for k, v in parts.items()]) \
    .sort_values("row_id").to_csv(C.SPLIT_DIR / "adult_split_seed463.csv", index=False)
print("Split saved to", C.SPLIT_DIR / "adult_split_seed463.csv")

Xtr, ytr = X.loc[parts["train"]], y.loc[parts["train"]]
Xva, yva = X.loc[parts["val"]], y.loc[parts["val"]]

# %% [markdown]
# ### 1(b.1) Stratified vs ordinary random sampling — quantified
#
# For each of 1,000 seeds we repeat the 60/20/20 split **with** and **without** stratification and record the
# absolute deviation (in percentage points) between each partition's `>50K` rate and the rate of the data being
# split. To show *when random sampling fails*, the experiment is repeated on smaller stratified subsamples
# ($n$ = 200, 1,000, 5,000) as well as on all 48,790 rows. A second experiment does the same for 5-fold CV
# (`KFold` vs `StratifiedKFold`) on the training partition. These are label-*marginal* statistics used only to
# compare splitting procedures; no model is fitted.

# %%
def split_deviation(yv, stratify, seed):
    idx = np.arange(len(yv))
    dev, te = train_test_split(idx, test_size=0.2, random_state=seed, stratify=yv if stratify else None)
    tr, va = train_test_split(dev, test_size=0.25, random_state=seed,
                              stratify=yv[dev] if stratify else None)
    base = yv.mean()
    return [abs(yv[p].mean() - base) * 100 for p in (tr, va, te)]


rng = np.random.default_rng(C.SEED)
yv_full = y.to_numpy()
R = 1000
rows = []
for n in [200, 1000, 5000, len(yv_full)]:
    if n < len(yv_full):
        sub, _ = train_test_split(np.arange(len(yv_full)), train_size=n, random_state=C.SEED, stratify=yv_full)
        yv = yv_full[sub]
    else:
        yv = yv_full
    for strat in [False, True]:
        devs = np.array([split_deviation(yv, strat, s) for s in range(R)])
        for j, part in enumerate(["train", "validation", "test"]):
            rows.append({"n": n, "method": "stratified" if strat else "random", "partition": part,
                         "mean_abs_dev_pp": devs[:, j].mean(), "p95_abs_dev_pp": np.quantile(devs[:, j], 0.95),
                         "max_abs_dev_pp": devs[:, j].max()})
dev_df = pd.DataFrame(rows)
dev_test = dev_df[dev_df.partition == "test"].drop(columns="partition")
display(dev_test.round(3))
dev_summary = dev_df.pivot_table(index=["n", "partition"], columns="method",
                                 values=["mean_abs_dev_pp", "p95_abs_dev_pp"]).round(3)
display(dev_summary)

# %%
fold_rows = []
ytr_np = ytr.to_numpy()
for seed in range(200):
    for name, splitter in [("KFold (random)", KFold(5, shuffle=True, random_state=seed)),
                           ("StratifiedKFold", StratifiedKFold(5, shuffle=True, random_state=seed))]:
        rates = [ytr_np[va_idx].mean() for _, va_idx in splitter.split(np.zeros(len(ytr_np)), ytr_np)]
        fold_rows.append({"splitter": name, "seed": seed,
                          "max_fold_dev_pp": 100 * np.max(np.abs(np.array(rates) - ytr_np.mean())),
                          "fold_rate_sd_pp": 100 * np.std(rates)})
fold_df = pd.DataFrame(fold_rows)
fold_summary = fold_df.groupby("splitter")[["max_fold_dev_pp", "fold_rate_sd_pp"]].agg(["mean", "max"]).round(3)
display(fold_summary)

# Small-sample failure of random K-fold: probability that some fold has very few positives.
small_rows = []
for n_small in [40, 100, 400]:
    sub, _ = train_test_split(np.arange(len(ytr_np)), train_size=n_small, random_state=C.SEED, stratify=ytr_np)
    ys = ytr_np[sub]  # subsamples of the training partition only
    for name, mk in [("KFold (random)", lambda s: KFold(5, shuffle=True, random_state=s)),
                     ("StratifiedKFold", lambda s: StratifiedKFold(5, shuffle=True, random_state=s))]:
        mins = [min(ys[v].sum() for _, v in mk(s).split(np.zeros(n_small), ys)) for s in range(500)]
        small_rows.append({"n": n_small, "splitter": name, "positives in sample": int(ys.sum()),
                           "mean of smallest fold positive count": np.mean(mins),
                           "P(a fold has <= 1 positive)": np.mean(np.array(mins) <= 1)})
small_df = pd.DataFrame(small_rows)
display(small_df.round(3))

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
ns = [200, 1000, 5000, len(yv_full)]
for k, method in enumerate(["random", "stratified"]):
    sub = dev_test[dev_test.method == method].set_index("n").loc[ns]
    axes[0].plot(range(len(ns)), sub["mean_abs_dev_pp"], "o-", label=f"{method}: mean")
    axes[0].plot(range(len(ns)), sub["p95_abs_dev_pp"], "s--", label=f"{method}: 95th pct")
axes[0].set_xticks(range(len(ns)), [f"{n:,}" for n in ns])
axes[0].set_xlabel("rows being split")
axes[0].set_ylabel("|test rate - overall rate| (percentage points)")
axes[0].set_title("Test-partition class-proportion deviation (1,000 seeds)")
axes[0].legend()
for name, g in fold_df.groupby("splitter"):
    axes[1].hist(g["max_fold_dev_pp"], bins=30, alpha=0.6, label=name)
axes[1].set_xlabel("max |fold rate - training rate| over 5 folds (pp)"); axes[1].set_xlim(left=0)
axes[1].set_ylabel("seeds")
axes[1].set_title("5-fold CV on the training partition (200 seeds)")
axes[1].legend()
fig.tight_layout()
C.savefig(fig, "q1_stratified_vs_random")
plt.show()

dev_tex = dev_test.pivot(index="n", columns="method", values=["mean_abs_dev_pp", "p95_abs_dev_pp", "max_abs_dev_pp"])
dev_tex.columns = [f"{m} {s.replace('_abs_dev_pp', '')}" for s, m in dev_tex.columns]
dev_tex = dev_tex.reset_index().rename(columns={"n": "rows split"})
dev_tex = dev_tex[["rows split", "random mean", "random p95", "random max",
                   "stratified mean", "stratified p95", "stratified max"]]
C.save_table(dev_tex, "q1_strat_vs_random", float_fmt="{:.3f}", formatters={"rows split": lambda v: f"{int(v):,}"})
C.save_table(small_df, "q1_small_sample_folds", float_fmt="{:.3f}")

# %% [markdown]
# **Interpretation.** Stratification makes the partition class rate equal to the data's rate up to
# integer rounding (deviation ≈ 0 pp at every $n$), whereas random splitting produces deviations that grow
# roughly like $1/\sqrt{n}$: negligible on 48,790 rows, but several percentage points at $n=200$, where
# a test set's positive rate can be visibly different from the population's. In 5-fold CV, random folds
# disagree with the training rate by up to ~1 pp even on 29k rows, while stratified folds are exact. In small
# samples, random folds can contain almost no positives, which makes recall/F1/AUC unstable or undefined.
#
# **When either approach can fail.**
# * *Random sampling* fails for **small or imbalanced** data (folds with no minority examples, high-variance
#   metrics) and in multi-class settings with rare classes.
# * *Stratification* only balances the **label marginal**: it does not protect against **grouped/duplicated
#   records** (needs group-aware splitting), **temporal drift** (needs time-ordered splits — Adult is a single
#   1994 snapshot, so deployment in later years is a distribution shift no random split can reveal),
#   **covariate shift**, or classes with fewer members than folds (scikit-learn warns and folds become
#   unbalanced). For continuous targets it requires binning (used for Ames in Q3).

# %% [markdown]
# ### 1(b.2) Target-dependent audit on the training partition only

# %%
tr = Xtr.assign(y=ytr)
miss_rate = pd.DataFrame({
    "rows": [int(tr["occupation"].isna().sum()), int(tr["occupation"].notna().sum()),
             int(tr["native_country"].isna().sum()), int(tr["native_country"].notna().sum())],
    "rate_>50K": [tr.loc[tr["occupation"].isna(), "y"].mean(), tr.loc[tr["occupation"].notna(), "y"].mean(),
                  tr.loc[tr["native_country"].isna(), "y"].mean(), tr.loc[tr["native_country"].notna(), "y"].mean()]},
    index=["occupation missing", "occupation observed", "native_country missing", "native_country observed"])
display(miss_rate.round(4))
print("Point-biserial correlation of fnlwgt with y (training):", round(np.corrcoef(tr["fnlwgt"], tr["y"])[0, 1], 4))
print("capital_gain >= 7,298 -> share >50K (training):",
      round(tr.loc[tr["capital_gain"] >= 7298, "y"].mean(), 4), "| n =", int((tr["capital_gain"] >= 7298).sum()))


def cramers_v(a, b):
    ct = pd.crosstab(a, b)
    n = ct.to_numpy().sum()
    expected = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / n
    chi2 = ((ct.to_numpy() - expected) ** 2 / expected).sum()
    r, k = ct.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))


cat_tr = tr[C.ADULT_CAT].fillna("Missing")
cv_mat = pd.DataFrame([[cramers_v(cat_tr[a], cat_tr[b]) for b in C.ADULT_CAT] for a in C.ADULT_CAT],
                      index=C.ADULT_CAT, columns=C.ADULT_CAT)
cv_target = pd.Series({c: cramers_v(cat_tr[c], tr["y"]) for c in C.ADULT_CAT}, name="V with target")
display(cv_mat.round(2))
display(cv_target.round(3).sort_values(ascending=False).to_frame())

# %% [markdown]
# Missingness is **informative**: people with missing occupation have a much lower `>50K` rate than people
# with an observed occupation (they are largely outside the labour force). Imputing the mode
# would erase this signal, so categorical missing values become an explicit `Missing` category (Q1c).
# `fnlwgt` is essentially uncorrelated with the target, and Cramér's V confirms the strong redundancy
# between `relationship`, `marital_status` and `sex`.

# %% [markdown]
# ## 1(c) Leakage-safe preprocessing pipeline
#
# All preprocessing lives inside a scikit-learn `Pipeline`/`ColumnTransformer`, so `fit` sees only the
# training data (or the training folds during cross-validation) and validation/test rows are only *transformed*:
#
# | Block | Step | Learned from training data | Why |
# |---|---|---|---|
# | numeric | `SimpleImputer(median)` | medians | robust to skew; also handles NaNs injected in Q5b |
# | numeric | `StandardScaler` (LR, k-NN, Gaussian NB) | means, SDs | equal footing for distances/penalties |
# | categorical | `SimpleImputer(constant='Missing')` | — | keeps the informative missingness signal |
# | categorical | `OneHotEncoder(min_frequency=30, handle_unknown='infrequent_if_exist')` | vocabulary | no false order; rare and **unseen** categories go to one pooled column |
# | NB only | zero-aware quantile binning + integer codes | bin edges, vocabulary | Categorical NB needs discrete inputs |

# %%
pre = C.make_linear_preprocessor().fit(Xtr)
names = pre.get_feature_names_out()
print("Output features after preprocessing (fitted on TRAIN only):", len(names))
num_step = pre.named_transformers_["num"]
learned = pd.DataFrame({"median (imputer)": num_step.named_steps["impute"].statistics_,
                        "mean (scaler)": num_step.named_steps["scale"].mean_,
                        "sd (scaler)": num_step.named_steps["scale"].scale_}, index=C.ADULT_NUM)
display(learned.round(2))
ohe = pre.named_transformers_["cat"].named_steps["onehot"]
infreq = {c: list(cats) for c, cats in zip(C.ADULT_CAT, ohe.infrequent_categories_) if cats is not None}
print("Categories pooled as 'infrequent' (seen < 30 times in training):")
for c, cats in infreq.items():
    print(f"  {c}: {len(cats)} -> {cats[:8]}{' ...' if len(cats) > 8 else ''}")

seen = {c: set(Xtr[c].dropna().unique()) for c in C.ADULT_CAT}
unseen_val = {c: sorted(set(Xva[c].dropna().unique()) - seen[c]) for c in C.ADULT_CAT}
print("Validation categories never seen in training:", {k: v for k, v in unseen_val.items() if v})

probe = Xva.iloc[[0]].copy()
probe["native_country"] = "Atlantis"   # a category that exists nowhere in the data
probe["occupation"] = np.nan
z = pd.Series(pre.transform(probe)[0], index=names)
print("Probe row -> active categorical columns:", list(z[(z == 1) & z.index.str.startswith("cat__")].index))

# %% [markdown]
# The unseen country `Atlantis` is mapped to the pooled `native_country_infrequent_sklearn` column and the
# missing occupation to `occupation_Missing`: inference never crashes and never uses information from
# outside the training data. Which transformations matter depends on the model family:
#
# | Model family | Imputation | Scaling | Categorical encoding | Notes |
# |---|---|---|---|---|
# | Logistic regression | required | **important** (penalty and solver treat coefficients on a common scale) | one-hot | missing-category indicator retains signal |
# | k-NN | required | **critical** (distances are dominated by large-range features such as `fnlwgt`) | one-hot | distance on 0/1 dummies vs z-scores is itself a design choice |
# | Naive Bayes | required | irrelevant for Categorical NB; Gaussian NB models per-feature variances | Categorical NB: integer codes; numeric features **binned** | binning on training quantiles only |
# | Trees / RF / boosting | required by scikit-learn | **irrelevant** (thresholds are invariant to monotone rescaling) | one-hot (or ordinal) | high-cardinality/continuous features attract spurious splits |
# | Dummy | none | none | none | ignores X |
#
# The next cell tests the two scaling claims empirically with 5-fold stratified CV on the training data.

# %%
cv5 = C.cv_splitter(5)
evidence = []
for label, model, scale in [("k-NN (k=25)", KNeighborsClassifier(n_neighbors=25), True),
                            ("k-NN (k=25)", KNeighborsClassifier(n_neighbors=25), False),
                            ("Decision tree (depth 8)", DecisionTreeClassifier(max_depth=8, random_state=C.SEED), True),
                            ("Decision tree (depth 8)", DecisionTreeClassifier(max_depth=8, random_state=C.SEED), False),
                            ("Logistic regression", LogisticRegression(max_iter=5000), True),
                            ("Logistic regression", LogisticRegression(max_iter=5000), False)]:
    pipe = Pipeline([("prep", C.make_linear_preprocessor(scale=scale)), ("model", model)])
    with C.Timer() as t:
        res = cross_validate(pipe, Xtr, ytr, cv=cv5, scoring=["f1_macro", "roc_auc"], n_jobs=C.N_JOBS,
                             return_estimator=label.startswith("Logistic"))
    row = {"model": label, "numeric scaling": "StandardScaler" if scale else "none (raw units)",
           "CV macro-F1": res["test_f1_macro"].mean(), "sd": res["test_f1_macro"].std(),
           "CV ROC-AUC": res["test_roc_auc"].mean(), "time_s": t.s}
    if "estimator" in res:
        row["solver iterations"] = int(np.mean([e.named_steps["model"].n_iter_[0] for e in res["estimator"]]))
    evidence.append(row)
evidence_df = pd.DataFrame(evidence)
display(evidence_df.round(4))
C.save_table(evidence_df.drop(columns=["time_s"]), "q1_scaling_evidence", float_fmt="{:.4f}",
             formatters={"solver iterations": lambda v: "--" if pd.isna(v) else f"{int(v):,}"})

# %% [markdown]
# **Evidence.** Without scaling, k-NN distances are dominated by `fnlwgt` (SD ≈ 10^5) and the capital
# variables, and macro-F1 collapses; the depth-8 tree gives *identical* results with or without scaling;
# logistic regression on raw units needs far more solver iterations and is worse at the same `C`, because the
# L2 penalty acts on coefficients whose scale depends on the feature units.

# %% [markdown]
# ## 1(d) Controlled leakage demonstration
#
# **Fixed factors:** same model (`LogisticRegression(C=1, max_iter=5000)`), same training partition, same five
# stratified folds, same metrics. **Only the procedure changes.**
#
# | Code | Procedure | Status |
# |---|---|---|
# | V0 | preprocessing inside the CV pipeline | **valid** |
# | L1 | imputer/scaler/encoder fitted on **all 48,790 rows** (incl. validation and test) before CV | ⚠️ **INVALID — demonstration only** |
# | L2 | add a *target-derived feature*: the mean income of each fine-grained “profile” computed from **all training labels, including the labels of the fold being scored** | ⚠️ **INVALID — demonstration only** |
# | V2 | the same profile feature, but target-encoded **inside** the pipeline (`TargetEncoder`, cross-fitted on the training fold only) | **valid** |
#
# The *profile* concatenates occupation, education, marital status, relationship, sex, race, workclass,
# 5-year age band and 10-hour band — a high-cardinality key, as practitioners often build for
# "target encoding". After CV, each procedure is also refitted on the whole training partition and scored on
# the **held-out validation partition**, where (as in deployment) validation labels cannot be used to build
# features. The gap between the CV estimate and this reality check is the *optimism* caused by leakage.

# %%
def profile_key(df):
    return (df["occupation"].fillna("Missing") + "|" + df["education_num"].astype(int).astype(str) + "|"
            + df["marital_status"] + "|" + df["relationship"] + "|" + df["sex"] + "|" + df["race"] + "|"
            + df["workclass"].fillna("Missing") + "|" + (df["age"] // 5 * 5).astype(int).astype(str) + "|"
            + (df["hours_per_week"] // 10 * 10).astype(int).astype(str))


prof_tr, prof_va = profile_key(Xtr), profile_key(Xva)
counts = prof_tr.value_counts()
print(f"Distinct profiles in training: {counts.size:,} for {len(prof_tr):,} rows; "
      f"singletons: {(counts == 1).sum():,} ({100 * (counts == 1).mean():.1f}% of profiles)")
print(f"Validation rows whose profile never occurs in training: {100 * (~prof_va.isin(counts.index)).mean():.1f}%")

LR = LogisticRegression(C=1.0, max_iter=5000)
SCORING = {"macro_f1": "f1_macro", "roc_auc": "roc_auc", "accuracy": "accuracy"}


def summarise(code, res, val_pred, val_score):
    return {"procedure": code,
            "CV macro-F1": res["test_macro_f1"].mean(), "CV sd": res["test_macro_f1"].std(),
            "CV ROC-AUC": res["test_roc_auc"].mean(),
            "Validation macro-F1": f1_score(yva, val_pred, average="macro"),
            "Validation ROC-AUC": roc_auc_score(yva, val_score)}


leak_rows = []
# V0 — valid pipeline
v0 = Pipeline([("prep", C.make_linear_preprocessor()), ("model", clone(LR))])
res = cross_validate(v0, Xtr, ytr, cv=cv5, scoring=SCORING, n_jobs=C.N_JOBS)
v0.fit(Xtr, ytr)
leak_rows.append(summarise("V0 valid pipeline", res, v0.predict(Xva), v0.predict_proba(Xva)[:, 1]))

# L1 — INVALID: unsupervised preprocessing fitted on ALL rows before cross-validation
INVALID_pre_all = C.make_linear_preprocessor().fit(X)            # sees validation + test rows
Ztr_leak, Zva_leak = INVALID_pre_all.transform(Xtr), INVALID_pre_all.transform(Xva)
res = cross_validate(clone(LR), Ztr_leak, ytr, cv=cv5, scoring=SCORING, n_jobs=C.N_JOBS)
l1 = clone(LR).fit(Ztr_leak, ytr)
leak_rows.append(summarise("L1 INVALID: preprocessing fitted on all rows", res, l1.predict(Zva_leak),
                           l1.predict_proba(Zva_leak)[:, 1]))
extra_cols = len(INVALID_pre_all.get_feature_names_out()) - len(names)
print("Extra one-hot columns created because validation/test categories entered the vocabulary:", extra_cols)

# L2 — INVALID: target-derived feature computed with the labels of the rows being scored
INVALID_profile_rate = ytr.groupby(prof_tr).transform("mean")       # includes each row's own label
Xtr_L2 = Xtr.assign(profile_rate=INVALID_profile_rate)
pre_L2 = ColumnTransformer([("base", C.make_linear_preprocessor(), C.ADULT_FEATURES),
                            ("leak", StandardScaler(), ["profile_rate"])])
l2 = Pipeline([("prep", pre_L2), ("model", clone(LR))])
res = cross_validate(l2, Xtr_L2, ytr, cv=cv5, scoring=SCORING, n_jobs=C.N_JOBS)
l2.fit(Xtr_L2, ytr)
# Reality check: validation labels are unknown, so the feature can only use TRAINING labels.
rate_map = ytr.groupby(prof_tr).mean()
Xva_L2 = Xva.assign(profile_rate=prof_va.map(rate_map).fillna(ytr.mean()).to_numpy())
leak_rows.append(summarise("L2 INVALID: target-derived profile feature", res, l2.predict(Xva_L2),
                           l2.predict_proba(Xva_L2)[:, 1]))

# V2 — valid: the same idea, target-encoded inside the pipeline (cross-fitted on training folds only)
Xtr_V2, Xva_V2 = Xtr.assign(profile=prof_tr), Xva.assign(profile=prof_va)
pre_V2 = ColumnTransformer([("base", C.make_linear_preprocessor(), C.ADULT_FEATURES),
                            ("te", TargetEncoder(target_type="binary", cv=5), ["profile"])])
v2 = Pipeline([("prep", pre_V2), ("model", clone(LR))])
res = cross_validate(v2, Xtr_V2, ytr, cv=cv5, scoring=SCORING, n_jobs=C.N_JOBS)
v2.fit(Xtr_V2, ytr)
leak_rows.append(summarise("V2 valid: in-pipeline target encoding", res, v2.predict(Xva_V2),
                           v2.predict_proba(Xva_V2)[:, 1]))

leak_df = pd.DataFrame(leak_rows)
leak_df["optimism (CV - val) F1"] = leak_df["CV macro-F1"] - leak_df["Validation macro-F1"]
display(leak_df.round(4))
C.save_table(leak_df, "q1_leakage_demo", float_fmt="{:.4f}")

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
xpos = np.arange(len(leak_df))
ax.bar(xpos - 0.18, leak_df["CV macro-F1"], width=0.36, yerr=leak_df["CV sd"], capsize=4,
       label="5-fold CV estimate (training partition)", color=["tab:green", "tab:red", "tab:red", "tab:green"])
ax.bar(xpos + 0.18, leak_df["Validation macro-F1"], width=0.36, label="held-out validation (reality check)",
       color="tab:gray")
for i, (a, b) in enumerate(zip(leak_df["CV macro-F1"], leak_df["Validation macro-F1"])):
    ax.text(i - 0.18, a + 0.012, f"{a:.3f}", ha="center", fontsize=8)
    ax.text(i + 0.18, b + 0.012, f"{b:.3f}", ha="center", fontsize=8)
ax.set_xticks(xpos, ["V0 valid", "L1 INVALID\n(prep on all rows)", "L2 INVALID\n(target-derived)", "V2 valid\n(in-pipeline TE)"])
ax.set_ylim(0.5, 1.02)
ax.set_ylabel("macro-F1")
ax.set_title("Controlled leakage demonstration (same model, folds and metric)")
ax.legend(loc="upper left")
C.savefig(fig, "q1_leakage_demo")
plt.show()

# %% [markdown]
# **Why the apparent improvement is untrustworthy.** In L2 most profiles are singletons, so the
# "profile rate" of a training row is largely *its own label*; when that row is in the CV validation fold, the
# model reads the answer from a feature that was computed with it. The CV estimate therefore rises sharply,
# but on genuinely unseen validation rows the feature cannot be computed from their labels and the model —
# which learned to trust it — performs no better (or worse) than the valid pipeline. The same feature built
# correctly (V2) gives an honest estimate that agrees with the validation score. L1 changes the estimate only
# marginally on 48k rows (medians, means and SDs barely move), but it is still invalid: it uses test-set
# feature values, it adds one-hot columns for categories that exist only outside training, and on small data or
# with supervised steps the same mistake can inflate results substantially.

# %% [markdown]
# ## 1(e) Dataset audit table, experimental-protocol diagram and failure modes

# %%
audit_rows = []
desc_map = {
    "age": ("numeric (int)", "17–90; 90 is a top-code", "keep; scale for LR/k-NN"),
    "workclass": ("nominal", "5.7% missing (jointly with occupation); 2 tiny levels", "'Missing' category; pool rare"),
    "fnlwgt": ("numeric (int)", "sampling weight, not a personal attribute; range ~1e4–1.5e6", "keep but flag; scale; control in Q4e"),
    "education": ("nominal", "1:1 relabelling of education-num", "drop (redundant)"),
    "education-num": ("ordinal (int)", "1–16", "keep as numeric"),
    "marital-status": ("nominal", "redundant with relationship/sex", "keep; note redundancy"),
    "occupation": ("nominal", "5.8% missing; missingness informative", "'Missing' category"),
    "relationship": ("nominal", "Husband/Wife encode sex + marriage", "keep; note redundancy"),
    "race": ("nominal", "sensitive attribute; 5 levels", "keep; fairness check"),
    "sex": ("nominal", "sensitive attribute", "keep; fairness check"),
    "capital-gain": ("numeric (int)", "91.7% zeros; 99,999 sentinel (top-code)", "keep; zero-aware bins for NB"),
    "capital-loss": ("numeric (int)", "95.3% zeros; heavy tail", "keep; zero-aware bins for NB"),
    "hours-per-week": ("numeric (int)", "1–99; 99 is a top-code", "keep; scale for LR/k-NN"),
    "native-country": ("nominal", "1.8% missing; 41 levels, rare/singleton levels", "'Missing'; pool levels < 30 rows"),
    "class": ("target (binary)", "23.9% '>50K' (imbalance 3.2:1)", "stratify; macro-F1/PR-AUC"),
}
for col in raw.columns:
    typ, issue, decision = desc_map[col]
    s = raw[col]
    rng_txt = (f"{s.min():,.0f} – {s.max():,.0f}" if pd.api.types.is_numeric_dtype(s)
               else f"{s.nunique()} levels")
    audit_rows.append({"variable": col, "type": typ, "unique": int(s.nunique()),
                       "missing (%)": round(100 * s.isna().mean(), 2), "range / levels": rng_txt,
                       "issue": issue, "decision": decision})
audit_df = pd.DataFrame(audit_rows)
display(audit_df)
C.save_table(audit_df, "q1_audit_table", float_fmt="{:.2f}", col_format="llrrlp{4.2cm}p{3.6cm}")

# %%
def box(ax, xy, w, h, text, fc, fontsize=8.5):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.04", fc=fc, ec="black", lw=0.8))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fontsize, wrap=True)


def arrow(ax, p, q):
    ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=1.0, color="black"))


fig, ax = plt.subplots(figsize=(13, 7))
ax.set_xlim(0, 13); ax.set_ylim(0, 7.4); ax.axis("off")
n_tr, n_va, n_te = (len(parts[k]) for k in ["train", "val", "test"])
box(ax, (0.2, 6.2), 2.6, 0.9, "Raw Adult data\nOpenML 1590\n48,842 x 15", "#e8eef7")
box(ax, (3.3, 6.2), 2.9, 0.9, "Label-free audit\ntypes, missing values,\nduplicates, anomalies", "#e8eef7")
box(ax, (6.7, 6.2), 2.7, 0.9, "Remove 52 exact\nduplicates; drop\n'education' -> 48,790", "#e8eef7")
box(ax, (9.9, 6.2), 2.9, 0.9, "Stratified 60/20/20 split\nrandom_state = 463\n(indices saved)", "#e8eef7")
for a, b in [((2.8, 6.65), (3.3, 6.65)), ((6.2, 6.65), (6.7, 6.65)), ((9.4, 6.65), (9.9, 6.65))]:
    arrow(ax, a, b)
box(ax, (0.3, 4.7), 3.6, 0.9, f"TRAINING 60%\n{n_tr:,} rows", "#d9f0d3", 10)
box(ax, (4.7, 4.7), 3.6, 0.9, f"VALIDATION 20%\n{n_va:,} rows", "#fff2cc", 10)
box(ax, (9.1, 4.7), 3.6, 0.9, f"TEST 20% (sealed)\n{n_te:,} rows", "#f4cccc", 10)
for xx in [2.1, 6.5, 10.9]:
    arrow(ax, (11.35, 6.2), (xx, 5.6))
box(ax, (0.3, 2.85), 3.6, 1.45, "Stratified 5-fold CV inside training\nPipeline refitted per fold\n(impute, scale, encode, bin)\nGridSearchCV, metric = macro-F1\n(Q2 b, Q4 b-d; fresh 10-fold in Q5 a)", "#d9f0d3")
box(ax, (4.7, 2.85), 3.6, 1.45, "Compare tuned models (Q2c, Q4e)\nerror analysis (Q2e)\npermutation importance (Q4e)\nrobustness (Q5b), paired bootstrap (Q5c)", "#fff2cc")
box(ax, (9.1, 2.85), 3.6, 1.45, "Untouched during development\nno EDA with labels,\nno tuning, no selection", "#f4cccc")
arrow(ax, (2.1, 4.7), (2.1, 4.3)); arrow(ax, (6.5, 4.7), (6.5, 4.3)); arrow(ax, (10.9, 4.7), (10.9, 4.3))
arrow(ax, (3.9, 3.55), (4.7, 3.55))
box(ax, (0.3, 0.9), 5.2, 1.3, "Freeze hyperparameters + selection rule\n(multi-criteria table, weights fixed in Q5d)\nsaved to results/models/*.json", "#e8eef7")
box(ax, (6.2, 0.9), 2.6, 1.3, "Refit frozen\ncandidates on\ntrain + validation", "#e8eef7")
box(ax, (9.4, 0.9), 3.3, 1.3, "ONE final evaluation\non test (Q5e)\nreport, no re-tuning", "#f4cccc")
arrow(ax, (6.5, 2.85), (3.0, 2.2)); arrow(ax, (5.5, 1.55), (6.2, 1.55)); arrow(ax, (8.8, 1.55), (9.4, 1.55))
arrow(ax, (10.9, 2.85), (11.0, 2.2))
ax.set_title("Experimental protocol (classification study, Questions 1, 2, 4, 5)", fontsize=12)
C.savefig(fig, "q1_protocol_diagram")
plt.show()

# %% [markdown]
# ### Failure modes that invalidate results even when the code runs
#
# The next cells quantify two of them on this dataset.

# %%
# (i) Duplicates crossing partitions if they had NOT been removed.
raw_idx = pd.RangeIndex(len(raw))
y_raw = (raw["class"].str.replace(".", "", regex=False) == ">50K").astype(int)
dev_r, te_r = train_test_split(raw_idx.to_numpy(), test_size=0.2, random_state=C.SEED, stratify=y_raw)
tr_r, va_r = train_test_split(dev_r, test_size=0.25, random_state=C.SEED, stratify=y_raw.iloc[dev_r])
part_of = pd.Series("train", index=raw_idx)
part_of.loc[va_r] = "val"; part_of.loc[te_r] = "test"
key = pd.util.hash_pandas_object(raw, index=False)
dup_groups = pd.DataFrame({"key": key, "part": part_of})[raw.duplicated(keep=False)]
straddle = dup_groups.groupby("key")["part"].nunique()
print(f"Duplicate groups: {straddle.size}; groups spanning >1 partition without de-duplication: "
      f"{int((straddle > 1).sum())}")

# (ii) Winner's curse: selecting among many models with the same held-out data.
rng = np.random.default_rng(C.SEED)
cand_scores = []
for m in range(60):
    feats = [str(f) for f in rng.choice(C.ADULT_FEATURES, size=4, replace=False)]
    nums = [f for f in feats if f in C.ADULT_NUM]; cats = [f for f in feats if f in C.ADULT_CAT]
    pre_m = ColumnTransformer(([("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), nums)] if nums else [])
                              + ([("cat", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="Missing")), ("o", C.make_onehot())]), cats)] if cats else []))
    mdl = Pipeline([("prep", pre_m), ("model", LogisticRegression(max_iter=3000))]).fit(Xtr[feats], ytr)
    cand_scores.append(mdl.predict(Xva[feats]))
cand_scores = np.array(cand_scores)
yv_np = yva.to_numpy()
wc_rows = []
for n_eval in [200, 1000, len(yv_np) // 2]:
    gaps = []
    for r in range(300):
        perm = rng.permutation(len(yv_np))
        A, B = perm[:n_eval], perm[n_eval: 2 * n_eval]
        fa = np.array([f1_score(yv_np[A], p[A], average="macro") for p in cand_scores])
        best = int(np.argmax(fa))
        gaps.append(fa[best] - f1_score(yv_np[B], cand_scores[best][B], average="macro"))
    wc_rows.append({"evaluation rows used for selection": n_eval, "candidates": len(cand_scores),
                    "mean optimism (selected - fresh)": np.mean(gaps), "sd": np.std(gaps),
                    "P(optimism > 0)": np.mean(np.array(gaps) > 0)})
wc_df = pd.DataFrame(wc_rows)
display(wc_df.round(4))
C.save_table(wc_df, "q1_winners_curse", float_fmt="{:.4f}",
             formatters={"evaluation rows used for selection": lambda v: f"{int(v):,}", "candidates": lambda v: f"{int(v)}"})
fm = {"dup_groups": int(straddle.size), "dup_straddle": int((straddle > 1).sum()),
      "winner_gap_small": float(wc_df.iloc[0]["mean optimism (selected - fresh)"]),
      "winner_gap_large": float(wc_df.iloc[-1]["mean optimism (selected - fresh)"])}
C.save_json(fm, C.MODEL_DIR / "q1_failure_mode_evidence.json")

# %% [markdown]
# 1. **Leakage through preprocessing or target-derived features** — demonstrated in 1(d): a target-derived
#    feature raised the CV macro-F1 dramatically while the held-out validation score did not improve.
#    The code runs without errors; only the protocol is wrong.
# 2. **Train–test contamination by duplicates / repeated entities** — without de-duplication, several
#    duplicate groups would straddle partitions (count above), so some "unseen" records would be memorised
#    copies. Group-aware splits are needed when entities repeat.
# 3. **Adaptive overfitting to evaluation data (test-set reuse)** — choosing the best of many candidates on the
#    same held-out data inflates that score (winner's curse, quantified above). Hence: tuning by CV inside
#    training, comparisons on validation, and a *single* test evaluation of frozen candidates.
# 4. **Distribution shift / temporal invalidity** — the data are a 1994 snapshot with a nominal USD 50k
#    threshold; i.i.d. random splits cannot detect that inflation and labour-market change make the model
#    obsolete for current deployment.
# 5. **Metric mis-specification under imbalance** — a ZeroR model scores ~0.76 accuracy with zero recall for
#    `>50K`; reporting accuracy alone would hide this (addressed with macro-F1, per-class metrics and PR-AUC).
# 6. **Uncontrolled randomness** — unfixed seeds or different folds per model make comparisons
#    irreproducible; all splits, folds and estimators here use `random_state = 463`.

# %%
macros = {
    "AdultRawN": C.fmt_int(prep_info["n_raw"]), "AdultDupN": C.fmt_int(prep_info["n_duplicates_removed"]),
    "AdultN": C.fmt_int(prep_info["n_clean"]), "AdultTrainN": C.fmt_int(len(parts["train"])),
    "AdultValN": C.fmt_int(len(parts["val"])), "AdultTestN": C.fmt_int(len(parts["test"])),
    "AdultPosRate": f"{100 * y.mean():.2f}", "AdultFeatN": str(len(names)),
    "DupStraddle": str(fm["dup_straddle"]), "DupGroups": str(fm["dup_groups"]),
    "WinnerGapSmall": f"{fm['winner_gap_small']:.4f}", "WinnerGapLarge": f"{fm['winner_gap_large']:.4f}",
    "LeakVzeroCV": f"{leak_df.loc[0, 'CV macro-F1']:.4f}", "LeakVzeroVal": f"{leak_df.loc[0, 'Validation macro-F1']:.4f}",
    "LeakLoneCV": f"{leak_df.loc[1, 'CV macro-F1']:.4f}", "LeakLoneVal": f"{leak_df.loc[1, 'Validation macro-F1']:.4f}",
    "LeakLtwoCV": f"{leak_df.loc[2, 'CV macro-F1']:.4f}", "LeakLtwoVal": f"{leak_df.loc[2, 'Validation macro-F1']:.4f}",
    "LeakVtwoCV": f"{leak_df.loc[3, 'CV macro-F1']:.4f}", "LeakVtwoVal": f"{leak_df.loc[3, 'Validation macro-F1']:.4f}",
    "ProfileSingletonPct": f"{100 * (counts == 1).mean():.1f}", "ProfileN": C.fmt_int(counts.size),
    "ProfileUnseenValPct": f"{100 * (~prof_va.isin(counts.index)).mean():.1f}",
    "ExtraVocabCols": str(extra_cols),
}
C.write_macros(macros, "q1_macros")
print("Question 1 complete. Tables:", sorted(p.name for p in C.TAB_DIR.glob("q1_*")))
