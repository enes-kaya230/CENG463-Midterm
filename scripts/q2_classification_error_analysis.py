# %% [markdown]
# # CENG 463 — Take-Home Midterm | Question 2
# ## Classification Algorithms and Error Analysis (Adult Census Income)
#
# **Objective:** compare fundamental classifiers and understand how representation, assumptions and decision
# thresholds influence outcomes.
#
# **Lecture anchors:** Lecture 2 (ZeroR baseline, accuracy, TP/FP/TN/FN, ROC, F-score, confusion matrix),
# Lecture 3 (Naive Bayes, Laplace smoothing, variants, decision thresholds), Lecture 4 (k-NN, distance
# weighting, normalisation), Labs 02–04 (pipelines, 1-SE rule, class imbalance, abstention thresholds).
#
# **Protocol (from Q1):** identical data, de-duplication and stratified split (`seed = 463`). All hyperparameters
# are chosen by **stratified 5-fold CV on the training partition** (selection metric **macro-F1**); the tuned
# models are then refitted on the full training partition and compared on the **validation** partition. The
# test partition is not touched.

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
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay,
                             f1_score, precision_recall_curve)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate

from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

import ceng463_common as C

C.set_plot_style()
np.random.seed(C.SEED)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

X, y, parts = C.load_adult_partitions()
Xtr, ytr = X.loc[parts["train"]], y.loc[parts["train"]]
Xva, yva = X.loc[parts["val"]], y.loc[parts["val"]]
cv5 = C.cv_splitter(5)
print(f"Training: {len(Xtr):,} rows ({ytr.mean():.4f} positive) | Validation: {len(Xva):,} rows ({yva.mean():.4f} positive)")

# %% [markdown]
# ## 2(a) Classifiers and compatible representations
#
# | Model | Representation (fitted on training folds only) | Why this representation |
# |---|---|---|
# | Majority-class dummy (ZeroR) | none (ignores X) | credible minimum reference (Lecture 2) |
# | Logistic regression (L2) | median-imputed **z-scored** numerics + one-hot categoricals (`Missing` and pooled rare levels) | linear log-odds model; penalty needs comparable scales |
# | **Categorical Naive Bayes** | numerics **discretised** into training-quantile bins (zero kept as its own bin for the zero-inflated capital variables) + integer-coded categoricals; a missing number or a level never seen in training gets code 0, which the classifier skips (standard NB marginalisation of a missing attribute) | Adult is mixed-type; Categorical NB is the natural NB variant once every attribute is discrete (the frequency-table NB of Lecture 3) |
# | Gaussian Naive Bayes (alternative) | z-scored numerics + one-hot | compared as a *representation* choice: the Gaussian assumption is violated by 0/1 dummies and zero-inflated variables |
# | k-Nearest Neighbours | z-scored numerics + one-hot | Euclidean/Manhattan distances require comparable scales (Q1c evidence) |
#
# Multinomial/Bernoulli NB are designed for count/binary text features and are not natural for this tabular data.

# %%
# The pipelines are built by the shared module (C.make_classifier) so that Questions 4 and 5 can rebuild the
# frozen models *identically* from the stored hyperparameters.
SEARCH_SPACES = {
    "Logistic regression": (C.make_classifier("Logistic regression"),
                            {"model__C": [0.001, 0.01, 0.1, 1, 10, 100],
                             "model__class_weight": [None, "balanced"]}),
    "Categorical NB": (C.make_classifier("Categorical NB"),
                       {"prep__num__bin__n_bins": [5, 10, 20, 40, 80, 160, 320, 640, 1280],
                        "model__alpha": [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0],
                        "model__fit_prior": [True, False]}),
    "Gaussian NB": (C.make_classifier("Gaussian NB"),
                    {"model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0],
                     "model__priors": [None, [0.5, 0.5]]}),
    "k-NN": (C.make_classifier("k-NN"),
             {"model__n_neighbors": [5, 15, 25, 51, 101, 151],
              "model__weights": ["uniform", "distance"], "model__p": [1, 2]}),
}
space_rows = []
for name, (_, grid) in SEARCH_SPACES.items():
    n_cfg = int(np.prod([len(v) for v in grid.values()]))
    space_rows.append({"model": name,
                       "search space": "; ".join(f"{k.split('__')[-1]} in {v}".replace("None", "empirical")
                                                 if k.endswith("priors") else f"{k.split('__')[-1]} in {v}"
                                                 for k, v in grid.items()),
                       "configurations": n_cfg, "fits (5-fold)": 5 * n_cfg})
space_df = pd.DataFrame(space_rows)
display(space_df)
C.save_table(space_df, "q2_search_spaces", col_format="lp{9cm}rr")

# %% [markdown]
# ## 2(b) Hyperparameter tuning — same protocol for every candidate
#
# `GridSearchCV` with the shared stratified 5-fold splitter, scoring dictionary
# {macro-F1, accuracy, balanced accuracy, ROC-AUC, PR-AUC (average precision)}, `refit="f1_macro"`.
# Every candidate configuration re-fits its whole pipeline (imputer, scaler, encoder, binner) inside each
# training fold. At least two hyperparameters are tuned for every non-dummy model (for both NB variants one of
# them is the class prior: empirical vs uniform). The representation itself (Gaussian-on-one-hot vs
# Categorical-on-bins) is a further controlled comparison between the two NB variants.

# %%
searches, cv_tables, best_rows = {}, {}, []
for name, (pipe, grid) in SEARCH_SPACES.items():
    gs = GridSearchCV(pipe, grid, scoring=C.CLASSIFICATION_SCORING, refit="f1_macro", cv=cv5,
                      n_jobs=C.N_JOBS, return_train_score=True)
    with C.Timer() as t:
        gs.fit(Xtr, ytr)
    searches[name] = gs
    res = pd.DataFrame(gs.cv_results_)
    cv_tables[name] = res
    b = gs.best_index_
    # How flat is the optimum? Count configurations within one standard error of the best mean (the 1-SE idea of
    # Lab 02); many such configurations mean the choice among them is not statistically meaningful.
    se = res.loc[b, "std_test_f1_macro"] / np.sqrt(cv5.get_n_splits())
    best_rows.append({"model": name,
                      "best hyperparameters": C.describe_params(gs.best_params_),
                      "CV macro-F1": res.loc[b, "mean_test_f1_macro"], "sd": res.loc[b, "std_test_f1_macro"],
                      "CV accuracy": res.loc[b, "mean_test_accuracy"], "CV ROC-AUC": res.loc[b, "mean_test_roc_auc"],
                      "CV PR-AUC": res.loc[b, "mean_test_average_precision"],
                      "train macro-F1": res.loc[b, "mean_train_f1_macro"],
                      "configs within 1 SE": int((res["mean_test_f1_macro"] >= res.loc[b, "mean_test_f1_macro"] - se).sum()),
                      "search time (s)": t.s})
    print(f"{name:20s} best={gs.best_params_}  CV macro-F1={gs.best_score_:.4f}  ({t.s:.1f}s)")

dummy_cv = cross_validate(DummyClassifier(strategy="most_frequent"), Xtr, ytr, cv=cv5,
                          scoring=C.CLASSIFICATION_SCORING, return_train_score=True)
best_rows.insert(0, {"model": "Majority dummy", "best hyperparameters": "strategy=most_frequent",
                     "CV macro-F1": dummy_cv["test_f1_macro"].mean(), "sd": dummy_cv["test_f1_macro"].std(),
                     "CV accuracy": dummy_cv["test_accuracy"].mean(), "CV ROC-AUC": dummy_cv["test_roc_auc"].mean(),
                     "CV PR-AUC": dummy_cv["test_average_precision"].mean(),
                     "train macro-F1": dummy_cv["train_f1_macro"].mean(), "configs within 1 SE": 1,
                     "search time (s)": float(np.sum(dummy_cv["fit_time"]))})
best_df = pd.DataFrame(best_rows)
display(best_df.round(4))
C.save_table(best_df.drop(columns=["search time (s)", "configs within 1 SE"]), "q2_tuning_results",
             float_fmt="{:.4f}", col_format="lp{5.2cm}rrrrrr")

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
r = cv_tables["Logistic regression"]
for cw, g in r.groupby(r["param_model__class_weight"].map(C.param_label)):
    g = g.sort_values("param_model__C")
    axes[0].errorbar(g["param_model__C"].astype(float), g["mean_test_f1_macro"], yerr=g["std_test_f1_macro"],
                     marker="o", capsize=3, label=f"class_weight={cw}")
    axes[0].plot(g["param_model__C"].astype(float), g["mean_train_f1_macro"], ls=":", color="gray")
axes[0].set_xscale("log"); axes[0].set_xlabel("C (inverse regularisation strength)")
axes[0].set_ylabel("5-fold CV macro-F1"); axes[0].set_title("Logistic regression (dotted = training)")
axes[0].legend()
r = cv_tables["Categorical NB"]
for alpha, g in r[r["param_model__fit_prior"] == searches["Categorical NB"].best_params_["model__fit_prior"]].groupby(
        "param_model__alpha"):
    g = g.sort_values("param_prep__num__bin__n_bins")
    axes[1].plot(g["param_prep__num__bin__n_bins"].astype(int), g["mean_test_f1_macro"], marker="o", ms=4,
                 label=f"alpha={float(alpha):g}")
axes[1].set_xscale("log", base=2); axes[1].set_xlabel("quantile bins per numeric attribute (representation)")
bin_grid = sorted(r["param_prep__num__bin__n_bins"].astype(int).unique())
axes[1].set_xticks(bin_grid, [str(b) for b in bin_grid]); axes[1].minorticks_off()
axes[1].set_title(f"Categorical NB (fit_prior={searches['Categorical NB'].best_params_['model__fit_prior']})")
axes[1].legend(fontsize=7, ncol=2)
r = cv_tables["k-NN"]
for (w, p), g in r.groupby([r["param_model__weights"], r["param_model__p"]]):
    g = g.sort_values("param_model__n_neighbors")
    axes[2].plot(g["param_model__n_neighbors"].astype(int), g["mean_test_f1_macro"], marker="o",
                 label=f"{w}, {'Manhattan' if p == 1 else 'Euclidean'}")
axes[2].set_xlabel("number of neighbours k"); axes[2].set_title("k-NN")
axes[2].legend()
fig.tight_layout()
C.savefig(fig, "q2_tuning_curves")
plt.show()

# %% [markdown]
# **Reading the curves.** Logistic regression is flat for $C\ge0.1$ (the data are large relative to 75
# features, so regularisation matters only when it is strong), and `class_weight="balanced"` shifts the operating
# point towards the minority class. Categorical NB depends more on the **representation** (number of bins) than on
# the smoothing constant: finer bins first help (they isolate informative values such as specific capital-gain
# amounts and single ages or hours), then hurt once the bins of `fnlwgt` and the capital variables become so small that
# their frequency estimates are noisy. Small smoothing constants are interchangeable because most cells still hold many
# training rows, while strong smoothing (alpha >= 1) penalises fine bins. The grid was widened until the optimum was
# interior (a first grid that ended at 80 bins had its optimum on the edge). k-NN shows the
# classic variance→bias trade-off in $k$; distance weighting overfits more for small $k$ (training macro-F1 → 1).

# %% [markdown]
# ## 2(c) Validation evaluation: accuracy, macro-F1, per-class P/R/F1, confusion matrices, ROC-AUC, PR-AUC
#
# The tuned pipelines (`refit=True`, i.e. refitted on all training rows) are evaluated once on the validation
# partition. Scores are positive-class probabilities, so threshold-free ROC-AUC and PR-AUC (average precision) are
# available for every model.

# %%
models = {"Majority dummy": DummyClassifier(strategy="most_frequent").fit(Xtr, ytr)}
models.update({name: gs.best_estimator_ for name, gs in searches.items()})
val_rows, per_class_rows, val_proba = [], [], {}
for name, m in models.items():
    proba = m.predict_proba(Xva)[:, 1]
    pred = m.predict(Xva)
    val_proba[name] = proba
    met = C.clf_metrics(yva, pred, proba)
    val_rows.append({"model": name, "accuracy": met["accuracy"], "balanced acc.": met["balanced_accuracy"],
                     "macro-F1": met["macro_f1"], "ROC-AUC": met["roc_auc"], "PR-AUC": met["pr_auc"]})
    for cls, suf in [("<=50K", "neg"), (">50K", "pos")]:
        per_class_rows.append({"model": name, "class": cls, "precision": met[f"precision_{suf}"],
                               "recall": met[f"recall_{suf}"], "F1": met[f"f1_{suf}"],
                               "support": int((yva == (1 if suf == "pos" else 0)).sum())})
val_df = pd.DataFrame(val_rows)
per_class_df = pd.DataFrame(per_class_rows)
display(val_df.round(4))
display(per_class_df.round(4))
C.save_table(val_df, "q2_validation_metrics", float_fmt="{:.4f}")
C.save_table(per_class_df, "q2_per_class_metrics", float_fmt="{:.4f}")
pd.DataFrame(val_proba, index=Xva.index).to_csv(C.TAB_DIR / "q2_validation_probabilities.csv")

# %%
fig, axes = plt.subplots(1, 5, figsize=(19, 3.6))
for ax, (name, m) in zip(axes, models.items()):
    pred = m.predict(Xva)
    disp = ConfusionMatrixDisplay.from_predictions(yva, pred, display_labels=C.CLASS_NAMES, cmap="Blues",
                                                   ax=ax, colorbar=False, values_format="d")
    cm = disp.confusion_matrix
    rates = cm / cm.sum(axis=1, keepdims=True)
    for (i, j), v in np.ndenumerate(cm):
        disp.text_[i, j].set_text(f"{v}\n({100 * rates[i, j]:.1f}%)")
    ax.set_title(name, fontsize=10)
fig.suptitle("Validation confusion matrices (counts and row-normalised %)", y=1.04)
fig.tight_layout()
C.savefig(fig, "q2_confusion_matrices")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for name in models:
    if name == "Majority dummy":
        continue
    RocCurveDisplay.from_predictions(yva, val_proba[name], name=name, ax=axes[0])
    PrecisionRecallDisplay.from_predictions(yva, val_proba[name], name=name, ax=axes[1])
axes[0].plot([0, 1], [0, 1], "k--", lw=0.8, label="chance (AUC = 0.5)")
axes[1].axhline(yva.mean(), color="k", ls="--", lw=0.8, label=f"chance (AP = {yva.mean():.3f})")
axes[0].set_title("ROC curves (validation)"); axes[1].set_title("Precision-recall curves (validation)")
axes[0].legend(fontsize=8); axes[1].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q2_roc_pr_curves")
plt.show()

# %% [markdown]
# **Which measure is most useful here?** Accuracy is dominated by the 76% majority class — the dummy already
# reaches ~0.76 while detecting no high earner. ROC-AUC is insensitive to the class ratio and makes models look
# closer than they are in the region that matters (few false positives among many negatives). For this task —
# identifying the minority `>50K` class while still classifying the majority correctly — **macro-F1** is the most
# useful *operating-point* metric (both classes weigh equally, so a model that ignores the minority class is heavily
# penalised), and **PR-AUC** is the most informative *threshold-free* complement because its baseline equals the
# prevalence (0.24) and it focuses on the positive class. Macro-F1 is therefore the selection metric throughout.

# %% [markdown]
# ## 2(d) Class imbalance: class-wise errors and controlled interventions
#
# For each family we keep the tuned hyperparameters fixed and change **one** factor:
#
# * **Reweighting** — `class_weight` (LR) or uniform class priors `fit_prior=False` (Categorical NB);
# * **Training-only random oversampling** — minority rows of the *training partition* are resampled with replacement
#   to a 1:1 ratio (validation untouched);
# * **Training-only random undersampling** — majority rows of the training partition are subsampled to 1:1;
# * **Threshold moving** — the probability threshold that maximises macro-F1 on **out-of-fold training predictions**
#   (5-fold `cross_val_predict`), then applied unchanged to validation.

# %%
rng = np.random.default_rng(C.SEED)
pos_idx, neg_idx = ytr.index[ytr == 1], ytr.index[ytr == 0]
over_idx = np.concatenate([neg_idx, rng.choice(pos_idx, size=len(neg_idx), replace=True)])
under_idx = np.concatenate([pos_idx, rng.choice(neg_idx, size=len(pos_idx), replace=False)])
print(f"Training rows: original {len(ytr):,} | oversampled {len(over_idx):,} | undersampled {len(under_idx):,}")


def best_threshold(y_true, proba):
    grid = np.linspace(0.05, 0.95, 181)
    scores = [f1_score(y_true, (proba >= t).astype(int), average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def tuned_with(name, **params):
    return clone(searches[name].best_estimator_).set_params(**params)


imb_rows = []
families = {
    "Logistic regression": {"reweight": ("model__class_weight", "balanced", None)},
    "Categorical NB": {"reweight": ("model__fit_prior", False, True)},
    "k-NN": {},
}
for fam, spec in families.items():
    base_params = {}
    if "reweight" in spec:
        key, on, off = spec["reweight"]
        base_params = {key: off}
    base = tuned_with(fam, **base_params)
    variants = {"none (natural prior)": (base, Xtr, ytr)}
    if "reweight" in spec:
        key, on, off = spec["reweight"]
        variants["reweighting" if fam != "Categorical NB" else "uniform prior"] = (tuned_with(fam, **{key: on}), Xtr, ytr)
    variants["oversample minority (train only)"] = (clone(base), Xtr.loc[over_idx], ytr.loc[over_idx])
    variants["undersample majority (train only)"] = (clone(base), Xtr.loc[under_idx], ytr.loc[under_idx])
    for vname, (est, Xf, yf) in variants.items():
        est.fit(Xf, yf)
        proba = est.predict_proba(Xva)[:, 1]
        met = C.clf_metrics(yva, (proba >= 0.5).astype(int), proba)
        imb_rows.append({"model": fam, "intervention": vname, "threshold": 0.5, **met})
    oof = cross_val_predict(clone(base), Xtr, ytr, cv=cv5, method="predict_proba", n_jobs=C.N_JOBS)[:, 1]
    t_star = best_threshold(ytr, oof)
    proba = clone(base).fit(Xtr, ytr).predict_proba(Xva)[:, 1]
    met = C.clf_metrics(yva, (proba >= t_star).astype(int), proba)
    imb_rows.append({"model": fam, "intervention": "threshold moving (OOF-tuned)", "threshold": t_star, **met})
d_met = C.clf_metrics(yva, models["Majority dummy"].predict(Xva), val_proba["Majority dummy"])
imb_rows.insert(0, {"model": "Majority dummy", "intervention": "none", "threshold": 0.5, **d_met})
imb_df = pd.DataFrame(imb_rows)
imb_df["FNR (missed >50K)"] = 1 - imb_df["recall_pos"]
imb_df["FPR"] = 1 - imb_df["recall_neg"]
show_cols = ["model", "intervention", "threshold", "accuracy", "balanced_accuracy", "macro_f1",
             "recall_pos", "precision_pos", "recall_neg", "FNR (missed >50K)", "FPR"]
display(imb_df[show_cols].round(4))
C.save_table(imb_df[show_cols].rename(columns={"balanced_accuracy": "bal. acc.", "macro_f1": "macro-F1",
                                               "recall_pos": "recall >50K", "precision_pos": "precision >50K",
                                               "recall_neg": "recall <=50K"}),
             "q2_imbalance_interventions", float_fmt="{:.3f}", col_format="llrrrrrrrrr")

# %%
fig, ax = plt.subplots(figsize=(12, 4.5))
lab = imb_df["model"].str.replace("Logistic regression", "LR").str.replace("Categorical NB", "CatNB") \
    + "\n" + imb_df["intervention"].str.replace(" (train only)", "", regex=False).str.replace(" (OOF-tuned)", "", regex=False)
xx = np.arange(len(imb_df))
ax.bar(xx - 0.27, imb_df["recall_pos"], 0.27, label="recall >50K (1 - FNR)")
ax.bar(xx, imb_df["recall_neg"], 0.27, label="recall <=50K (1 - FPR)")
ax.bar(xx + 0.27, imb_df["accuracy"], 0.27, label="accuracy", color="gray")
ax.plot(xx, imb_df["macro_f1"], "kD", label="macro-F1")
ax.set_xticks(xx, lab, fontsize=7, rotation=90)
ax.set_ylim(0, 1.05); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False)
ax.set_title("Class-wise errors under imbalance interventions (validation)", pad=30)
C.savefig(fig, "q2_imbalance_interventions")
plt.show()

# %% [markdown]
# ### Can aggregate accuracy conceal important failures? Sub-group errors of the tuned logistic regression

# %%
lr_best = searches["Logistic regression"].best_estimator_
pred_lr = lr_best.predict(Xva)
grp_rows = []
for col in ["sex", "race"]:
    for level, idx in Xva.groupby(col).groups.items():
        yt, yp = yva.loc[idx], pd.Series(pred_lr, index=Xva.index).loc[idx]
        if (yt == 1).sum() < 20:
            continue
        m = C.clf_metrics(yt, yp)
        grp_rows.append({"attribute": col, "group": level, "rows": len(idx), "rate >50K": yt.mean(),
                         "accuracy": m["accuracy"], "recall >50K": m["recall_pos"],
                         "precision >50K": m["precision_pos"], "macro-F1": m["macro_f1"]})
grp_df = pd.DataFrame(grp_rows)
display(grp_df.round(4))
C.save_table(grp_df, "q2_subgroup_errors", float_fmt="{:.3f}")

# %% [markdown]
# **Interpretation.** All interventions trade majority-class correctness for minority recall: reweighting,
# resampling and threshold moving raise the recall of `>50K` substantially while accuracy *falls*, so accuracy
# would have rejected the more useful models. The dummy has the highest-looking accuracy among weak models
# and zero recall for `>50K`. Sub-group analysis shows the same masking effect inside one model: groups with low
# base rates (e.g. women) obtain *higher* accuracy but much lower recall of their high earners, so an aggregate
# accuracy number conceals a systematic failure that matters for fairness.

# %% [markdown]
# ## 2(e) Error analysis on validation examples (finalised candidate)
#
# The finalised Q2 candidate is the model with the best CV macro-F1 on the training partition (selection uses no
# validation or test labels). Its validation errors are grouped by explicit, reproducible rules, related to input
# characteristics, and the resulting hypotheses are tested with **training-side cross-validation only**.

# %%
best_name = max(searches, key=lambda n: searches[n].best_score_)
final = searches[best_name].best_estimator_
print("Finalised Q2 candidate:", best_name, searches[best_name].best_params_)
proba = final.predict_proba(Xva)[:, 1]
pred = (proba >= 0.5).astype(int)
ev = Xva.copy()
ev["y"], ev["pred"], ev["p_>50K"] = yva, pred, proba
ev["error"] = np.where((ev.y == 0) & (ev.pred == 1), "FP", np.where((ev.y == 1) & (ev.pred == 0), "FN", "correct"))
SPOUSE = ("Husband", "Wife")


def pattern(r):
    """Deterministic rules, applied in order (first match wins)."""
    if 0.4 <= r["p_>50K"] <= 0.6:
        return "P1 borderline score (0.4-0.6)"
    if r["capital_gain"] > 0 or r["capital_loss"] > 0:
        return "P2 non-zero capital gain/loss"
    spouse = r["relationship"] in SPOUSE
    if r["error"] == "FP":
        if spouse and r["p_>50K"] >= 0.9:
            return "P3 FP: spouse, over-confident (p >= 0.9)"
        return "P4 FP: spouse, moderate score" if spouse else "P5 FP: no spouse in household"
    return "P6 FN: no spouse in household" if not spouse else "P7 FN: spouse, low score"


err = ev[ev.error != "correct"].copy()
err["pattern"] = err.apply(pattern, axis=1)
summary = err.groupby(["pattern", "error"]).size().unstack(fill_value=0)
summary["total"] = summary.sum(axis=1)
summary["share of errors"] = summary["total"] / len(err)
summary["median p(>50K)"] = err.groupby("pattern")["p_>50K"].median()
display(summary)
print(f"Validation errors: {len(err):,} of {len(ev):,} ({100 * len(err) / len(ev):.1f}%) | "
      f"FP={int((err.error == 'FP').sum())}, FN={int((err.error == 'FN').sum())}")
C.save_table(summary.reset_index(), "q2_error_patterns", float_fmt="{:.3f}")

# %%
def slice_errors(col, bins=None, labels=None):
    key = pd.cut(ev[col], bins=bins, labels=labels, right=False) if bins is not None else ev[col].fillna("Missing")
    g = ev.groupby(key, observed=True)
    return pd.DataFrame({"rows": g.size(), "rate >50K": g["y"].mean(),
                         "error rate": g.apply(lambda d: (d.error != "correct").mean(), include_groups=False),
                         "FN rate among >50K": g.apply(lambda d: (d.error == "FN").sum() / max(1, (d.y == 1).sum()), include_groups=False),
                         "FP rate among <=50K": g.apply(lambda d: (d.error == "FP").sum() / max(1, (d.y == 0).sum()), include_groups=False)})


slices = {"relationship": slice_errors("relationship"),
          "education_num": slice_errors("education_num", [0, 9, 10, 13, 14, 17], ["<HS", "HS", "some college/assoc", "Bachelors", "Masters+"]),
          "hours_per_week": slice_errors("hours_per_week", [0, 35, 41, 50, 100], ["<35", "35-40", "41-49", "50+"]),
          "capital_gain": slice_errors("capital_gain", [0, 1, 5000, 7000, 1e6], ["0", "1-4,999", "5,000-6,999", ">=7,000"])}
for k, v in slices.items():
    print("Slice:", k)
    display(v.round(3))
slice_tex = pd.concat({k: v for k, v in slices.items()}).reset_index()
slice_tex.columns = ["attribute", "level"] + list(slice_tex.columns[2:])
C.save_table(slice_tex, "q2_error_slices", float_fmt="{:.3f}")

# %%
pick = pd.concat([
    err[err.error == "FP"].sort_values("p_>50K", ascending=False).head(6),
    err[err.error == "FN"].sort_values("p_>50K").head(6),
    err[err.pattern.str.startswith("P1")].sample(4, random_state=C.SEED),
])
show = pick[["age", "workclass", "education_num", "marital_status", "occupation", "relationship", "sex",
             "capital_gain", "capital_loss", "hours_per_week", "y", "p_>50K", "error", "pattern"]]
display(show.round(3))
C.save_table(show.reset_index().rename(columns={"education_num": "edu", "hours_per_week": "hours",
                                                "capital_gain": "gain", "capital_loss": "loss",
                                                "marital_status": "marital"}),
             "q2_error_examples", float_fmt="{:.2f}", col_format="rrlrllllrrrrrlp{3.0cm}",
             formatters={"age": lambda v: f"{v:.0f}", "edu": lambda v: f"{v:.0f}", "gain": lambda v: f"{v:,.0f}",
                         "loss": lambda v: f"{v:,.0f}", "hours": lambda v: f"{v:.0f}", "p_>50K": lambda v: f"{v:.3f}"})

# %% [markdown]
# ### Are the candidate's confidences trustworthy? Calibration on validation
#
# Over-confident errors (P3) suggest a probability problem rather than a ranking problem. A reliability curve
# compares the mean predicted probability with the observed frequency of `>50K` in 10 equal-count bins.

# %%
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

fig, ax = plt.subplots(figsize=(5.8, 4.6))
cal_rows = []
for name in ["Logistic regression", "Categorical NB", "Gaussian NB", "k-NN"]:
    pr = val_proba[name]
    frac, mean_pred = calibration_curve(yva, pr, n_bins=10, strategy="quantile")
    ax.plot(mean_pred, frac, "o-", ms=4, label=name)
    cal_rows.append({"model": name, "Brier score": brier_score_loss(yva, pr),
                     "log-loss": log_loss(yva, np.clip(pr, 1e-6, 1 - 1e-6)),
                     "share with p<0.01 or p>0.99": np.mean((pr < 0.01) | (pr > 0.99))})
ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
ax.set_xlabel("mean predicted P(>50K) in bin"); ax.set_ylabel("observed share >50K")
ax.set_title("Reliability curves (validation)"); ax.legend(fontsize=8)
C.savefig(fig, "q2_calibration")
plt.show()
cal_df = pd.DataFrame(cal_rows)
display(cal_df.round(4))
C.save_table(cal_df, "q2_calibration", float_fmt="{:.4f}")

# %% [markdown]
# ### Testing a hypothesis from the errors: Naive Bayes double-counts redundant evidence
#
# `relationship`, `marital_status` and `sex` encode almost the same information for married people (a *Husband* is,
# by definition, a married man). Naive Bayes multiplies their likelihood ratios as if they were independent, so the
# evidence "married man" is counted roughly three times. The table compares, on the **training partition**, the
# log-odds contribution Naive Bayes assigns to each common combination (sum of the three single-attribute
# log-likelihood ratios) with the log-likelihood ratio of the *combination itself*.

# %%
trn = Xtr.assign(y=ytr.to_numpy())
combo_rows = []


def log_lr(mask):
    p1 = (mask & (trn.y == 1)).sum() / (trn.y == 1).sum()
    p0 = (mask & (trn.y == 0)).sum() / (trn.y == 0).sum()
    return np.log(p1 / p0)


for (rel, mar, sx), g in trn.groupby(["relationship", "marital_status", "sex"]):
    if len(g) < 500:
        continue
    single = (log_lr(trn.relationship == rel) + log_lr(trn.marital_status == mar) + log_lr(trn.sex == sx))
    joint = log_lr((trn.relationship == rel) & (trn.marital_status == mar) & (trn.sex == sx))
    combo_rows.append({"relationship": rel, "marital_status": mar, "sex": sx, "rows": len(g),
                       "NB log-odds evidence (sum of 3)": single, "joint log-likelihood ratio": joint,
                       "double-counted log-odds": single - joint})
combo_df = pd.DataFrame(combo_rows).sort_values("rows", ascending=False)
display(combo_df.round(3))
C.save_table(combo_df, "q2_nb_double_counting", float_fmt="{:.2f}")

# %% [markdown]
# ### Concrete improvements, checked by 5-fold CV on the training partition only (no test labels)
#
# 1. **Remove redundant attributes for Naive Bayes** (keep `relationship`, drop `marital_status` and `sex`) to reduce
#    double counting (hypothesis above).
# 2. **Tune the decision threshold inside the training folds** (`TunedThresholdClassifierCV`, nested within the
#    outer CV) to trade the excess false positives for false negatives.
# 3. **Model non-linear numeric effects in the linear model** (cubic splines) — the error slices show step-like
#    effects of capital gain, age and hours that a single linear slope cannot represent.

# %%
from sklearn.model_selection import TunedThresholdClassifierCV

nb_params = searches["Categorical NB"].best_params_
nb_reduced = Pipeline([("prep", C.make_nb_categorical_preprocessor(
    nb_params["prep__num__bin__n_bins"], cat_cols=[c for c in C.ADULT_CAT if c not in ("marital_status", "sex")])),
    ("model", C.MissingAwareCategoricalNB(alpha=nb_params["model__alpha"], fit_prior=nb_params["model__fit_prior"]))])
nb_thresh = TunedThresholdClassifierCV(clone(searches["Categorical NB"].best_estimator_), scoring="f1_macro",
                                       cv=C.cv_splitter(5, seed=C.SEED + 1), random_state=C.SEED)
spline_prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("spline", SplineTransformer(n_knots=6, degree=3, knots="quantile",
                                                   extrapolation="constant"))]), C.ADULT_NUM),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")), ("onehot", C.make_onehot())]),
     C.ADULT_CAT)])
lr_params = {k.replace("model__", ""): v for k, v in searches["Logistic regression"].best_params_.items()}
lr_spline = Pipeline([("prep", spline_prep), ("model", LogisticRegression(max_iter=5000, **lr_params))])

variants = {"Categorical NB (tuned, all attributes)": None,
            "Categorical NB without marital_status and sex": nb_reduced,
            "Categorical NB + threshold tuned in training folds": nb_thresh,
            "Logistic regression (tuned, linear numeric effects)": None,
            "Logistic regression + cubic splines on numeric features": lr_spline}
imp_rows = []
for vname, est in variants.items():
    if est is None:
        fam = "Categorical NB" if vname.startswith("Categorical") else "Logistic regression"
        r_ = cv_tables[fam].loc[searches[fam].best_index_]
        imp_rows.append({"variant": vname, "CV macro-F1": r_["mean_test_f1_macro"], "sd": r_["std_test_f1_macro"],
                         "CV accuracy": r_["mean_test_accuracy"], "CV ROC-AUC": r_["mean_test_roc_auc"]})
        continue
    r_ = cross_validate(est, Xtr, ytr, cv=cv5, scoring=C.CLASSIFICATION_SCORING, n_jobs=C.N_JOBS)
    imp_rows.append({"variant": vname, "CV macro-F1": r_["test_f1_macro"].mean(), "sd": r_["test_f1_macro"].std(),
                     "CV accuracy": r_["test_accuracy"].mean(), "CV ROC-AUC": r_["test_roc_auc"].mean()})
imp_df = pd.DataFrame(imp_rows)
display(imp_df.round(4))
C.save_table(imp_df, "q2_improvement_check", float_fmt="{:.4f}", col_format="lrrrr")

# %% [markdown]
# **Error patterns and their input characteristics.** (Numbers refer to the tables above.)
#
# * **Over-confident false positives among spouses (P3/P4)** dominate the errors. The relationship slice shows that
#   the false-positive rate among *Husbands* who earn `<=50K` is far higher than in any other group. The
#   double-counting table explains why: for married men Naive Bayes adds the evidence of `relationship = Husband`,
#   `marital_status = Married-civ-spouse` and `sex = Male`, although the three attributes are nearly the same fact;
#   the summed log-odds exceed the joint log-likelihood ratio by a large margin, pushing scores to ≈ 1.
# * **False negatives without a spouse (P6)**: high earners who are single, own-child or not-in-family receive the
#   opposite, equally over-counted, negative evidence.
# * **Borderline scores (P1)** are intrinsically ambiguous profiles at a hard USD 50k cut-off.
# * **Capital gain/loss (P2)** is a minority of errors for the binned model (bins capture the step at ≈ USD 7k);
#   the linear model, which uses one slope, benefits from splines instead.
#
# **Improvements tested without test labels:** see the CV table — removing the redundant attributes and tuning the
# threshold inside the training folds both target the false-positive excess of Naive Bayes; splines address the
# non-linear numeric effects of the linear model. Further options are tree ensembles that learn interactions
# (Question 4) and probability calibration.

# %%
frozen = {}
for name, gs in searches.items():
    frozen[name] = {"params": {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item())
                               for k, v in gs.best_params_.items()},
                    "cv_macro_f1": float(gs.best_score_),
                    "cv_macro_f1_sd": float(cv_tables[name].loc[gs.best_index_, "std_test_f1_macro"])}
nontree = {k: v for k, v in frozen.items()}
best_nb = max(["Categorical NB", "Gaussian NB"], key=lambda n: frozen[n]["cv_macro_f1"])
strongest = max(nontree, key=lambda n: nontree[n]["cv_macro_f1"])
C.save_json({"frozen": frozen, "best_naive_bayes": best_nb, "strongest_non_tree": strongest},
            C.MODEL_DIR / "q2_frozen_hyperparameters.json")
print("Strongest non-tree classifier (by CV macro-F1):", strongest, "| best NB variant:", best_nb)

vm = val_df.set_index("model")
macros = {"QtwoBest": strongest, "QtwoBestNB": best_nb}
for key, name in [("LR", "Logistic regression"), ("CNB", "Categorical NB"), ("GNB", "Gaussian NB"), ("KNN", "k-NN"),
                  ("Dummy", "Majority dummy")]:
    macros[f"Val{key}F"] = f"{vm.loc[name, 'macro-F1']:.4f}"
    macros[f"Val{key}Acc"] = f"{vm.loc[name, 'accuracy']:.4f}"
    macros[f"Val{key}PR"] = f"{vm.loc[name, 'PR-AUC']:.4f}"
    macros[f"Val{key}ROC"] = f"{vm.loc[name, 'ROC-AUC']:.4f}"
macros["ErrN"] = C.fmt_int(len(err)); macros["ErrFP"] = C.fmt_int((err.error == "FP").sum())
macros["ErrFN"] = C.fmt_int((err.error == "FN").sum())
macros["ErrPct"] = f"{100 * len(err) / len(ev):.1f}"
for key, name in [("LR", "Logistic regression"), ("CNB", "Categorical NB"), ("GNB", "Gaussian NB"), ("KNN", "k-NN")]:
    macros[f"CV{key}F"] = f"{frozen[name]['cv_macro_f1']:.4f}"
    macros[f"CV{key}Sd"] = f"{frozen[name]['cv_macro_f1_sd']:.4f}"
ib = imb_df.set_index(["model", "intervention"])
macros["LRThr"] = f"{ib.loc[('Logistic regression', 'threshold moving (OOF-tuned)'), 'threshold']:.3f}"
macros["LRThrF"] = f"{ib.loc[('Logistic regression', 'threshold moving (OOF-tuned)'), 'macro_f1']:.4f}"
macros["LRBalF"] = f"{ib.loc[('Logistic regression', 'reweighting'), 'macro_f1']:.4f}"
macros["LRBalRec"] = f"{ib.loc[('Logistic regression', 'reweighting'), 'recall_pos']:.3f}"
macros["LRBalAcc"] = f"{ib.loc[('Logistic regression', 'reweighting'), 'accuracy']:.4f}"
macros["LRRec"] = f"{ib.loc[('Logistic regression', 'none (natural prior)'), 'recall_pos']:.3f}"
gd = grp_df.set_index(["attribute", "group"])
for key, lvl in [("Fem", ("sex", "Female")), ("Male", ("sex", "Male")), ("Black", ("race", "Black")),
                 ("White", ("race", "White"))]:
    present = lvl in gd.index  # a group with < 20 positives is not reported (only possible on small subsamples)
    macros[f"Grp{key}Acc"] = f"{gd.loc[lvl, 'accuracy']:.3f}" if present else "n/a"
    macros[f"Grp{key}Rec"] = f"{gd.loc[lvl, 'recall >50K']:.3f}" if present else "n/a"
iv = imp_df.set_index("variant")["CV macro-F1"]
macros["ImpNBReduced"] = f"{iv['Categorical NB without marital_status and sex']:.4f}"
macros["ImpNBThresh"] = f"{iv['Categorical NB + threshold tuned in training folds']:.4f}"
macros["ImpLRSpline"] = f"{iv['Logistic regression + cubic splines on numeric features']:.4f}"
cd = cal_df.set_index("model")
macros["BrierLR"] = f"{cd.loc['Logistic regression', 'Brier score']:.4f}"
macros["BrierCNB"] = f"{cd.loc['Categorical NB', 'Brier score']:.4f}"
macros["ExtremeCNB"] = f"{100 * cd.loc['Categorical NB', 'share with p<0.01 or p>0.99']:.1f}"
macros["ExtremeLR"] = f"{100 * cd.loc['Logistic regression', 'share with p<0.01 or p>0.99']:.1f}"
C.write_macros(macros, "q2_macros")
print("Question 2 complete.")
