# %% [markdown]
# # CENG 463 — Take-Home Midterm | Question 5
# ## Robustness, Statistical Comparison and Model Selection (Adult Census Income)
#
# **Objective:** make a defensible final model choice based on more than a single headline metric.
#
# **Lecture anchors:** Lecture 2 (evaluation, confusion matrix, F-score), Lab 02–03 (cross-validation, 1-SE rule),
# Lab 04 §10 and Lab 05 §19 (select first, then open the test set **once**, refitting the winner on all
# development data), Lecture 7 / Lab 07 (ensembles, variance).
#
# **Protocol.** All candidates were tuned in Questions 2 and 4 with the same stratified 5-fold CV on the training
# partition; their hyperparameters are loaded *frozen* from `results/models/`. Parts (a)–(d) use only the training
# and validation partitions. The selection rule is written to disk in (e) **before** the test partition is
# materialised; the test set is then used exactly once for all frozen candidates.

# %% [markdown]
# ## 0. Setup and frozen candidates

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
from sklearn.metrics import ConfusionMatrixDisplay, average_precision_score, f1_score, roc_auc_score

import ceng463_common as C

C.set_plot_style()
np.random.seed(C.SEED)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

X, y, parts = C.load_adult_partitions()
Xtr, ytr = X.loc[parts["train"]], y.loc[parts["train"]]
Xva, yva = X.loc[parts["val"]], y.loc[parts["val"]]
ytr_np, yva_np = ytr.to_numpy(), yva.to_numpy()
# The test partition is deliberately NOT materialised here; see 5(e).

q2 = C.load_json(C.MODEL_DIR / "q2_frozen_hyperparameters.json")["frozen"]
q4 = C.load_json(C.MODEL_DIR / "q4_frozen_hyperparameters.json")["frozen"]
CANDIDATES = {
    "Logistic regression": ("Q2", "linear (probabilistic)", q2["Logistic regression"]["params"]),
    "Categorical NB": ("Q2", "probabilistic (generative)", q2["Categorical NB"]["params"]),
    "k-NN": ("Q2", "instance-based", q2["k-NN"]["params"]),
    "Decision tree": ("Q4", "single tree", q4["Decision tree"]["params"]),
    "Random forest": ("Q4", "ensemble (bagging)", q4["Random forest"]["params"]),
    "AdaBoost": ("Q4", "ensemble (boosting)", q4["AdaBoost"]["params"]),
    "Gradient boosting": ("Q4", "ensemble (boosting)", q4["Gradient boosting"]["params"]),
}
NAMES = list(CANDIDATES)
cand_df = pd.DataFrame([{"candidate": n, "from": src, "type": typ, "frozen hyperparameters": C.describe_params(p)}
                        for n, (src, typ, p) in CANDIDATES.items()])
display(cand_df)
C.save_table(cand_df, "q5_candidates", col_format="lllp{8.5cm}")

# %% [markdown]
# ## 5(a) Cross-validation: mean and variation across folds
#
# The tuning CV of Q2/Q4 selected the best of many configurations on the same folds, so its best score is
# optimistically biased (winner's curse, Q1e). Here every frozen candidate is re-evaluated with a **fresh** stratified
# 10-fold split of the training partition (seed 464); the folds are identical for all candidates, so fold-wise
# differences are paired. Out-of-fold (OOF) predictions are kept for 5(c).

# %%
cv10 = C.cv_splitter(10, seed=C.SEED + 1)
folds = list(cv10.split(Xtr, ytr))


def fold_job(name, k):
    tr_idx, te_idx = folds[k]
    m = C.make_classifier(name, CANDIDATES[name][2]).fit(Xtr.iloc[tr_idx], ytr.iloc[tr_idx])
    return name, k, m.predict_proba(Xtr.iloc[te_idx])[:, 1], m.predict(Xtr.iloc[te_idx])


heavy = {"Random forest": 0, "Gradient boosting": 1, "AdaBoost": 2, "k-NN": 3}
jobs = sorted([(n, k) for n in NAMES for k in range(len(folds))], key=lambda j: heavy.get(j[0], 9))
with C.Timer() as t:
    out = Parallel(n_jobs=C.N_JOBS)(delayed(fold_job)(n, k) for n, k in jobs)
print(f"{len(jobs)} fold fits in {t.s:.0f}s")
oof_proba = {n: np.zeros(len(ytr)) for n in NAMES}
oof_pred = {n: np.zeros(len(ytr), dtype=int) for n in NAMES}
fold_rows = []
for name, k, proba, pred in out:
    te_idx = folds[k][1]
    oof_proba[name][te_idx], oof_pred[name][te_idx] = proba, pred
    yt = ytr_np[te_idx]
    fold_rows.append({"model": name, "fold": k + 1, "macro-F1": f1_score(yt, pred, average="macro"),
                      "accuracy": float(np.mean(yt == pred)), "ROC-AUC": roc_auc_score(yt, proba),
                      "PR-AUC": average_precision_score(yt, proba)})
fold_df = pd.DataFrame(fold_rows)
cv_summary = fold_df.groupby("model").agg(**{
    "CV macro-F1 mean": ("macro-F1", "mean"), "CV macro-F1 sd": ("macro-F1", "std"),
    "min": ("macro-F1", "min"), "max": ("macro-F1", "max"),
    "accuracy mean": ("accuracy", "mean"), "accuracy sd": ("accuracy", "std"),
    "ROC-AUC mean": ("ROC-AUC", "mean"), "PR-AUC mean": ("PR-AUC", "mean")}).loc[NAMES]
cv_summary["tuning CV (Q2/Q4, 5-fold)"] = [ (q2 if CANDIDATES[n][0] == "Q2" else q4)[n]["cv_macro_f1"] for n in NAMES]
cv_summary = cv_summary.sort_values("CV macro-F1 mean", ascending=False)
display(cv_summary.round(4))
C.save_table(cv_summary.reset_index(), "q5_cv_summary", float_fmt="{:.4f}")
RANKED = cv_summary.index.tolist()
BEST, SECOND = RANKED[0], RANKED[1]
print(f"Best by fresh 10-fold CV: {BEST}; runner-up: {SECOND}")

# %%
wide = fold_df.pivot(index="fold", columns="model", values="macro-F1")[RANKED]
diff = wide.sub(wide[BEST], axis=0)
paired_tab = pd.DataFrame({"mean difference to best": diff.mean(), "sd of fold differences": diff.std(),
                           "folds where best is better": (diff < 0).sum()}).drop(index=BEST)
display(paired_tab.round(4))
C.save_table(paired_tab.reset_index().rename(columns={"model": "model"}), "q5_fold_differences", float_fmt="{:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
for k in wide.index:
    axes[0].plot(range(len(RANKED)), wide.loc[k], color="gray", alpha=0.35, lw=0.8)
axes[0].errorbar(range(len(RANKED)), wide.mean(), yerr=wide.std(), fmt="o", color="tab:blue", capsize=4,
                 label="mean ± sd over 10 folds")
axes[0].set_xticks(range(len(RANKED)), RANKED, rotation=20, fontsize=8)
axes[0].set_ylabel("macro-F1 (fold)"); axes[0].set_title("10-fold CV on training (grey lines = same fold)")
axes[0].legend(fontsize=8)
axes[1].boxplot([diff[c] for c in RANKED[1:]], tick_labels=RANKED[1:])
axes[1].axhline(0, color="k", lw=0.8)
axes[1].set_ylabel(f"fold macro-F1 minus {BEST}"); axes[1].set_title("Paired fold-wise differences")
axes[1].tick_params(axis="x", rotation=20, labelsize=8)
fig.tight_layout()
C.savefig(fig, "q5_cv_comparison")
plt.show()

# %% [markdown]
# **Reading the CV results.** The fold-to-fold standard deviation describes how much a score varies when the
# evaluation fold changes; it is *not* the standard error of the mean, and because the ten training sets overlap
# heavily the folds are not independent, so naive t-tests on fold scores are over-confident. The paired view
# (right) is more informative: a model can have overlapping mean ± sd bars with the best model and still lose on
# nearly every fold.

# %% [markdown]
# ## 5(b) Robustness: increasing missing-feature rates on validation data
#
# **Scenario.** At deployment, census-style questionnaires are often incomplete (Adult already has 7.4% of rows with
# missing answers). We simulate *item non-response*: every validation cell is blanked independently with probability
# $s \in \{0, 0.1, 0.2, 0.3, 0.4, 0.5\}$ (missing completely at random, all 13 predictors). Five independent masks are
# drawn per severity; **the identical corrupted copies are scored by every model**, and every model is trained once
# on the clean training partition (no re-training). Each pipeline handles missing values in its own leakage-safe way
# (training medians, a `Missing` category, Naive Bayes skipping the attribute).

# %%
fitted, timing_rows = {}, []
for name in NAMES:
    m, fit_s, inf_ms = C.time_fit_predict(C.make_classifier(name, CANDIDATES[name][2]), Xtr, ytr, Xva, n_fit=1, n_pred=5)
    fitted[name] = m
    timing_rows.append({"model": name, "train time (s, 1 core)": fit_s, "inference (ms/1k rows)": inf_ms})
    print(f"{name:20s} fit {fit_s:7.2f}s | inference {inf_ms:7.2f} ms per 1,000 rows")
timing_df = pd.DataFrame(timing_rows).set_index("model")
fitted["Random forest"].set_params(model__n_jobs=C.N_JOBS)  # faster scoring below; predictions unchanged

SEVERITIES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
REPS = 5
corrupt = {(s, r): (Xva if s == 0 else C.inject_mcar(Xva, s, seed=C.SEED * 1000 + int(round(s * 100)) * 10 + r))
           for s in SEVERITIES for r in (range(1) if s == 0 else range(REPS))}
print("realised missing share per severity:",
      {s: round(float(np.mean([corrupt[(s, r)].isna().to_numpy().mean() for r in range(1 if s == 0 else REPS)])), 3)
       for s in SEVERITIES})
# predict() equals "P(>50K) > 0.5" for every candidate (argmax of two class probabilities); checked on clean data,
# so each corrupted copy needs only one predict_proba call.
for name in NAMES:
    mismatch = int(np.sum((fitted[name].predict_proba(Xva)[:, 1] > 0.5).astype(int) != fitted[name].predict(Xva)))
    print(f"{name:20s} rows where predict() != (proba > 0.5): {mismatch}")
rob_rows = []
for name in NAMES:
    for (s, r), Xc in corrupt.items():
        proba = fitted[name].predict_proba(Xc)[:, 1]
        pred = (proba > 0.5).astype(int)
        rob_rows.append({"model": name, "severity": s, "rep": r, "macro-F1": f1_score(yva_np, pred, average="macro"),
                         "accuracy": float(np.mean(pred == yva_np)), "ROC-AUC": roc_auc_score(yva_np, proba),
                         "recall >50K": float(np.mean(pred[yva_np == 1] == 1)),
                         "predicted positive rate": float(pred.mean())})
rob = pd.DataFrame(rob_rows)
rob_mean = rob.groupby(["model", "severity"]).mean(numeric_only=True).drop(columns="rep")
rob_sd = rob.groupby(["model", "severity"])["macro-F1"].std().fillna(0.0)
rob_tab = rob_mean["macro-F1"].unstack("severity").loc[NAMES]
rob_tab.columns = [f"{int(c * 100)}%" for c in rob_tab.columns]
rob_tab["mean 10-50%"] = rob_mean["macro-F1"].unstack("severity").loc[NAMES, [s for s in SEVERITIES if s > 0]].mean(axis=1)
rob_tab["drop at 30%"] = rob_tab["0%"] - rob_tab["30%"]
rob_tab = rob_tab.sort_values("mean 10-50%", ascending=False)
display(rob_tab.round(4))
C.save_table(rob_tab.reset_index(), "q5_robustness", float_fmt="{:.4f}")
pos_rate = rob_mean["predicted positive rate"].unstack("severity").loc[NAMES]
pos_rate.columns = [f"{int(c * 100)}%" for c in pos_rate.columns]
display(pos_rate.round(3))
C.save_table(pos_rate.reset_index(), "q5_robustness_positive_rate", float_fmt="{:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for name in rob_tab.index:
    mu = rob_mean.loc[name, "macro-F1"]
    axes[0].errorbar(np.array(SEVERITIES) * 100, mu.to_numpy(), yerr=rob_sd.loc[name].to_numpy(), marker="o", ms=4,
                     capsize=3, label=name)
    axes[1].plot(np.array(SEVERITIES) * 100, rob_mean.loc[name, "predicted positive rate"].to_numpy(), marker="o", ms=4,
                 label=name)
axes[0].set_xlabel("share of validation cells blanked at random (%)"); axes[0].set_ylabel("validation macro-F1")
axes[0].set_title("Macro-F1 vs missing-data severity (mean ± sd over 5 masks)"); axes[0].legend(fontsize=8)
axes[1].axhline(yva.mean(), color="k", ls="--", lw=0.8, label=f"true share of >50K ({yva.mean():.3f})")
axes[1].set_xlabel("share of validation cells blanked at random (%)"); axes[1].set_ylabel("share predicted >50K")
axes[1].set_title("How each model's predictions drift"); axes[1].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q5_robustness")
plt.show()

# %% [markdown]
# **Interpretation.** Missingness removes evidence, so every model degrades, but at very different rates. What
# matters is *how a pipeline fills the gap*: a missing value replaced by the training median is a confident but wrong
# statement ("this person works exactly 40 hours"), and a `Missing` level that was informative in training (missing
# occupation meant *low* income) becomes misleading when values go missing at random. The right panel shows the
# resulting drift of the predicted positive rate, which is the mechanism behind most of the lost macro-F1. Models that
# spread their decision over many attributes degrade gracefully; models that depend on a few dominant splits degrade
# quickly when exactly those values are blanked.

# %% [markdown]
# ## 5(c) Paired bootstrap confidence interval for a difference between two models
#
# **Sampling unit:** one person (row). **Resamples:** $B = 10{,}000$. In each resample we draw $n$ rows with
# replacement and compute the macro-F1 of *both* models on the *same* rows; the 2.5th and 97.5th percentiles of the
# difference form a 95% percentile interval. Primary analysis: validation predictions of the models trained on the
# training partition. Secondary analysis: the out-of-fold predictions of 5(a).

# %%
B = 10_000
val_pred = {n: fitted[n].predict(Xva) for n in NAMES}
simple_ref = "Logistic regression" if "Logistic regression" not in (BEST, SECOND) else "Decision tree"
comparisons = [(BEST, SECOND), (BEST, simple_ref)]  # runner-up, and the simplest strong alternative
boot_rows, boot_store = [], {}
for a, b in comparisons:
    for label, yy, pa, pb in [("validation", yva_np, val_pred[a], val_pred[b]),
                              ("10-fold OOF (training)", ytr_np, oof_pred[a], oof_pred[b])]:
        res = C.paired_bootstrap_macro_f1(yy, pa, pb, n_boot=B, seed=C.SEED)
        lo, hi = np.percentile(res["diff"], [2.5, 97.5])
        a_lo, a_hi = np.percentile(res["score_a"], [2.5, 97.5])
        b_lo, b_hi = np.percentile(res["score_b"], [2.5, 97.5])
        boot_store[(a, b, label)] = res
        boot_rows.append({"comparison (A - B)": f"{a} - {b}", "predictions": label, "n rows": len(yy),
                          "observed difference": res["observed"], "95% CI low": lo, "95% CI high": hi,
                          "P(difference > 0)": float(np.mean(res["diff"] > 0)),
                          "A alone 95% CI": f"[{a_lo:.3f}, {a_hi:.3f}]", "B alone 95% CI": f"[{b_lo:.3f}, {b_hi:.3f}]"})
boot_df = pd.DataFrame(boot_rows)
display(boot_df.round(4))
C.save_table(boot_df, "q5_paired_bootstrap", float_fmt="{:.4f}", col_format="p{4.2cm}p{2.3cm}rrrrrll")

fig, axes = plt.subplots(1, len(comparisons), figsize=(6.5 * len(comparisons), 4), squeeze=False)
for ax, (a, b) in zip(axes[0], comparisons):
    res = boot_store[(a, b, "validation")]
    lo, hi = np.percentile(res["diff"], [2.5, 97.5])
    ax.hist(res["diff"], bins=60, color="tab:blue", alpha=0.75)
    ax.axvline(0, color="k", lw=1)
    ax.axvline(lo, color="tab:red", ls="--", label=f"95% CI [{lo:.4f}, {hi:.4f}]")
    ax.axvline(hi, color="tab:red", ls="--")
    ax.set_xlabel("macro-F1 difference (A - B) in a bootstrap resample"); ax.set_ylabel("resamples")
    ax.set_title(f"A = {a}, B = {b} (validation, B = {B:,})", fontsize=10); ax.legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q5_paired_bootstrap")
plt.show()

# %% [markdown]
# **What the interval permits — and what it does not.** It quantifies the uncertainty of the macro-F1 difference
# that comes from the *finite sample of evaluation rows*, for these two fitted models. If it excludes 0, the ranking
# of these two models on this population is unlikely to be an accident of which validation rows were drawn. It does
# **not** capture (i) variability due to the training sample or the random seed (the models are held fixed),
# (ii) the selection effect of having picked the two best of seven candidates, (iii) distribution shift between the
# validation data and future data, or (iv) whether a difference of this size matters in practice. The individual
# ("A alone", "B alone") intervals overlap even when the paired interval excludes 0: pairing removes the large share
# of variance that both models have in common (they make many of the same mistakes), which is why unpaired
# intervals are the wrong tool for comparing two models on the same rows.

# %% [markdown]
# ## 5(d) Multi-criteria selection with a sensitivity analysis
#
# | Criterion | Measurement (all on training/validation data) | Direction | Weight | Why this weight |
# |---|---|---|---|---|
# | Predictive performance | fresh 10-fold CV macro-F1 (5a) | higher | 0.35 | the purpose of the model is to identify both income classes |
# | Robustness | mean validation macro-F1 under 10–50% MCAR missingness (5b) | higher | 0.20 | incomplete answers are the most likely deployment problem |
# | Interpretability | 1–5 rubric (below) | higher | 0.15 | decisions about individuals, sensitive attributes (sex, race) → accountability |
# | Implementation complexity | tuned hyperparameters + 2 per custom component | lower | 0.15 | custom code and many knobs raise maintenance and error risk |
# | Inference cost | ms per 1,000 predictions (log scale) | lower | 0.10 | scoring large populations repeatedly |
# | Training cost | seconds on one core (log scale) | lower | 0.05 | one-off and small at this data size |
#
# **Interpretability rubric:** 5 = a single small rule set (≤ 32 leaves); 4 = additive per-attribute model whose
# parameters can be read (logistic coefficients, Naive Bayes likelihood tables) or a single larger tree; 3 = additive
# ensemble of one-feature stumps; 2 = no global model but case-based explanations (nearest neighbours); 1 = hundreds of
# deep or interacting trees that need post-hoc explanation tools. Each criterion is min–max normalised over the
# candidates to $[0,1]$ (1 = best); costs are log-transformed first because they span orders of magnitude.

# %%
def n_tuned(name):
    return len(CANDIDATES[name][2])


CUSTOM_COMPONENTS = {"Categorical NB": 3, "AdaBoost": 1, "Gradient boosting": 1}  # binner, encoder, NB variant / wrapper
dt_leaves = fitted["Decision tree"].named_steps["model"].get_n_leaves()
ada_depth = CANDIDATES["AdaBoost"][2].get("model__estimator__estimator__max_depth", 1)
INTERP = {"Logistic regression": (4, "additive log-odds; one coefficient per (one-hot) attribute level"),
          "Categorical NB": (4, "additive per-attribute likelihood tables; independence assumption"),
          "k-NN": (2, "no global model; explanation by similar training cases"),
          "Decision tree": (5 if dt_leaves <= 32 else 4, f"one global rule set with {dt_leaves} leaves"),
          "Random forest": (1, "hundreds of deep, decorrelated trees"),
          "AdaBoost": (3 if ada_depth == 1 else 1, f"weighted sum of {CANDIDATES['AdaBoost'][2].get('model__estimator__n_estimators')} depth-{ada_depth} trees"),
          "Gradient boosting": (1, "hundreds of interacting trees fitted to residuals")}
crit = pd.DataFrame({
    "performance (CV macro-F1)": cv_summary.loc[NAMES, "CV macro-F1 mean"],
    "robustness (MCAR macro-F1)": rob_tab.loc[NAMES, "mean 10-50%"],
    "interpretability (1-5)": pd.Series({n: INTERP[n][0] for n in NAMES}),
    "implementation complexity (points)": pd.Series({n: n_tuned(n) + 2 * CUSTOM_COMPONENTS.get(n, 0) for n in NAMES}),
    "inference (ms/1k rows)": timing_df.loc[NAMES, "inference (ms/1k rows)"],
    "training time (s, 1 core)": timing_df.loc[NAMES, "train time (s, 1 core)"],
}).loc[NAMES]
DIRECTION = {"performance (CV macro-F1)": (True, False), "robustness (MCAR macro-F1)": (True, False),
             "interpretability (1-5)": (True, False), "implementation complexity (points)": (False, False),
             "inference (ms/1k rows)": (False, True), "training time (s, 1 core)": (False, True)}
BASE_W = pd.Series({"performance (CV macro-F1)": 0.35, "robustness (MCAR macro-F1)": 0.20,
                    "interpretability (1-5)": 0.15, "implementation complexity (points)": 0.15,
                    "inference (ms/1k rows)": 0.10, "training time (s, 1 core)": 0.05})
assert abs(BASE_W.sum() - 1) < 1e-12


def normalise(df, method="minmax"):
    out = pd.DataFrame(index=df.index)
    for c, (benefit, log) in DIRECTION.items():
        v = np.log10(df[c]) if log else df[c].astype(float)
        if method == "rank":
            r = v.rank(ascending=not benefit, method="average")  # rank 1 = best
            out[c] = (len(v) - r) / (len(v) - 1)
        else:
            s = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else v * 0 + 1
            out[c] = s if benefit else 1 - s
    return out


norm = normalise(crit)
scores = norm.mul(BASE_W).sum(axis=1).sort_values(ascending=False)
mcda = crit.copy()
mcda["weighted score"] = scores
mcda["rank"] = mcda["weighted score"].rank(ascending=False).astype(int)
mcda = mcda.sort_values("rank")
display(mcda.round(4))
display(pd.DataFrame({n: INTERP[n] for n in NAMES}, index=["score", "justification"]).T)
C.save_table(mcda.reset_index().rename(columns={"index": "model"}), "q5_mcda_table", float_fmt="{:.3f}",
             formatters={"performance (CV macro-F1)": lambda v: f"{v:.4f}", "robustness (MCAR macro-F1)": lambda v: f"{v:.4f}",
                         "interpretability (1-5)": lambda v: f"{int(v)}", "implementation complexity (points)": lambda v: f"{int(v)}",
                         "inference (ms/1k rows)": lambda v: f"{v:.2f}", "training time (s, 1 core)": lambda v: f"{v:.2f}"},
             col_format="lrrrrrrrr")
C.save_table(pd.DataFrame({"model": NAMES, "interpretability": [INTERP[n][0] for n in NAMES],
                           "justification": [INTERP[n][1] for n in NAMES]}), "q5_interpretability", col_format="lrp{8cm}")
MCDA_WINNER = scores.index[0]
print("MCDA winner with base weights:", MCDA_WINNER, "| margin over runner-up:", round(scores.iloc[0] - scores.iloc[1], 4))

# %% [markdown]
# ### Sensitivity analysis: does the choice survive other weightings?
#
# 1. **One-at-a-time:** each criterion's weight is varied from 0 to 0.7 while the other weights keep their relative
#    proportions (renormalised to sum to 1).
# 2. **Random weights:** 10,000 weight vectors from (i) a Dirichlet distribution concentrated around the base weights
#    (concentration 50) and (ii) the uniform Dirichlet(1,…,1), i.e. any weighting at all.
# 3. **Named scenarios** and an alternative **rank-based normalisation**.

# %%
crits = list(BASE_W.index)
sweep = np.linspace(0, 0.7, 29)
fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharey=True)
oat_rows = []
for ax, c in zip(axes.ravel(), crits):
    curves = {n: [] for n in NAMES}
    winners = []
    for w in sweep:
        wv = BASE_W.drop(c) / BASE_W.drop(c).sum() * (1 - w)
        wv[c] = w
        sc = norm.mul(wv[crits]).sum(axis=1)
        for n in NAMES:
            curves[n].append(sc[n])
        winners.append(sc.idxmax())
    for n in NAMES:
        ax.plot(sweep, curves[n], label=n, lw=2 if n == MCDA_WINNER else 1)
    ax.axvline(BASE_W[c], color="k", ls=":", lw=1)
    ax.set_title(c, fontsize=10); ax.set_xlabel("weight of this criterion")
    changes = [f"{sweep[i]:.2f}: {winners[i]}" for i in range(1, len(sweep)) if winners[i] != winners[i - 1]]
    oat_rows.append({"criterion": c, "base weight": BASE_W[c], "winner at weight 0": winners[0],
                     "winner at weight 0.7": winners[-1], "switch points": "; ".join(changes) if changes else "none"})
axes[0, 0].set_ylabel("weighted score"); axes[1, 0].set_ylabel("weighted score")
axes[0, 0].legend(fontsize=7)
fig.suptitle("One-at-a-time weight sensitivity (dotted line = base weight)", y=1.01)
fig.tight_layout()
C.savefig(fig, "q5_weight_sensitivity")
plt.show()
oat_df = pd.DataFrame(oat_rows)
display(oat_df)
C.save_table(oat_df, "q5_oat_sensitivity", float_fmt="{:.2f}", col_format="p{3.6cm}rp{2.6cm}p{2.6cm}p{5.2cm}")

rng = np.random.default_rng(C.SEED)
dir_rows = {}
for label, alpha in [("Dirichlet around base weights (conc. 50)", 50 * BASE_W.to_numpy()),
                     ("uniform Dirichlet(1,...,1)", np.ones(len(crits)))]:
    W = rng.dirichlet(alpha, size=10_000)
    win_names = np.array(NAMES)[np.argmax(norm.loc[NAMES, crits].to_numpy() @ W.T, axis=0)]
    dir_rows[label] = pd.Series(win_names).value_counts(normalize=True).reindex(NAMES).fillna(0.0)
dir_df = pd.DataFrame(dir_rows)
display(dir_df.round(3))
C.save_table(dir_df.reset_index().rename(columns={"index": "model"}), "q5_dirichlet_wins", float_fmt="{:.3f}")

SCENARIOS = {
    "base weights": BASE_W,
    "equal weights": pd.Series(1 / len(crits), index=crits),
    "performance only": pd.Series([1, 0, 0, 0, 0, 0], index=crits, dtype=float),
    "performance + robustness": pd.Series([0.5, 0.5, 0, 0, 0, 0], index=crits, dtype=float),
    "interpretability first": pd.Series([0.25, 0.15, 0.40, 0.10, 0.05, 0.05], index=crits),
    "deployment cost first": pd.Series([0.25, 0.15, 0.05, 0.15, 0.30, 0.10], index=crits),
}
norm_rank = normalise(crit, method="rank")
scen_rows = []
for sname, w in SCENARIOS.items():
    s_mm = norm.mul(w).sum(axis=1).sort_values(ascending=False)
    s_rk = norm_rank.mul(w).sum(axis=1).sort_values(ascending=False)
    scen_rows.append({"scenario": sname, "winner (min-max)": s_mm.index[0], "runner-up (min-max)": s_mm.index[1],
                      "margin": s_mm.iloc[0] - s_mm.iloc[1], "winner (rank-based)": s_rk.index[0]})
scen_df = pd.DataFrame(scen_rows)
display(scen_df.round(3))
C.save_table(scen_df, "q5_scenarios", float_fmt="{:.3f}")

fig, ax = plt.subplots(figsize=(8, 4))
dir_df.plot.bar(ax=ax)
ax.set_ylabel("share of weight vectors where the model wins"); ax.set_title("Random-weight sensitivity (10,000 draws each)")
ax.tick_params(axis="x", rotation=25)
C.savefig(fig, "q5_dirichlet_wins")
plt.show()

# %% [markdown]
# ## 5(e) Freeze, then evaluate all frozen candidates once on the untouched test set
#
# **Frozen selection rule (written before the test partition is loaded):** select the candidate with the highest
# multi-criteria score under the base weights (5d); if two candidates are within 0.02 points, prefer the higher fresh
# 10-fold CV macro-F1. Decision threshold: 0.5 on the predicted probability for every model (as tuned). Every frozen
# candidate is refitted on the full development data (training + validation, 39,032 rows) — the procedure of Lab 04 §10 —
# and evaluated once on the 9,758 test rows. The test results are reported for all candidates but **cannot change the
# selection**.

# %%
top2 = scores.iloc[:2]
SELECTED = top2.index[0]
if top2.iloc[0] - top2.iloc[1] < 0.02 and cv_summary.loc[top2.index[1], "CV macro-F1 mean"] > cv_summary.loc[top2.index[0], "CV macro-F1 mean"]:
    SELECTED = top2.index[1]
freeze = {"selected_model": SELECTED, "selection_rule": "highest MCDA score (base weights); within 0.02 -> higher fresh 10-fold CV macro-F1",
          "base_weights": BASE_W.to_dict(), "threshold": 0.5,
          "candidates": {n: {"family": n, "params": CANDIDATES[n][2]} for n in NAMES},
          "mcda_scores": scores.to_dict(), "cv_macro_f1": cv_summary["CV macro-F1 mean"].to_dict()}
C.save_json(freeze, C.MODEL_DIR / "q5_frozen_selection.json")
print("FROZEN before opening the test set -> selected model:", SELECTED)

# %%
# ---- The test partition is materialised for the first and only time here. ----
Xte, yte = X.loc[parts["test"]], y.loc[parts["test"]]
yte_np = yte.to_numpy()
Xdev, ydev = pd.concat([Xtr, Xva]), pd.concat([ytr, yva])
print(f"Development rows: {len(Xdev):,} | test rows: {len(Xte):,} (positive rate {yte.mean():.4f})")


def refit_and_test(name):
    m = C.make_classifier(name, CANDIDATES[name][2]).fit(Xdev, ydev)
    return name, m.predict_proba(Xte)[:, 1], m.predict(Xte)


test_out = Parallel(n_jobs=min(len(NAMES), C.N_JOBS))(delayed(refit_and_test)(n) for n in NAMES)
test_rows, test_pred = [], {}
for name, proba, pred in test_out:
    test_pred[name] = pred
    met = C.clf_metrics(yte_np, pred, proba)
    boot = C.paired_bootstrap_macro_f1(yte_np, pred, pred, n_boot=B, seed=C.SEED)["score_a"]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    test_rows.append({"model": name, "selected": "yes" if name == SELECTED else "", "test macro-F1": met["macro_f1"],
                      "95% CI": f"[{lo:.3f}, {hi:.3f}]", "accuracy": met["accuracy"], "balanced acc.": met["balanced_accuracy"],
                      "ROC-AUC": met["roc_auc"], "PR-AUC": met["pr_auc"], "recall >50K": met["recall_pos"],
                      "precision >50K": met["precision_pos"], "recall <=50K": met["recall_neg"],
                      "CV macro-F1 (5a)": cv_summary.loc[name, "CV macro-F1 mean"],
                      "val. macro-F1": f1_score(yva_np, val_pred[name], average="macro")})
test_df = pd.DataFrame(test_rows).set_index("model").loc[RANKED].reset_index()
display(test_df.round(4))
C.save_table(test_df, "q5_test_results", float_fmt="{:.4f}", col_format="llrlrrrrrrrrr")

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.4))
for ax, norm_ in zip(axes[:2], [None, "true"]):
    ConfusionMatrixDisplay.from_predictions(yte_np, test_pred[SELECTED], display_labels=C.CLASS_NAMES, cmap="Blues",
                                            normalize=norm_, values_format="d" if norm_ is None else ".3f", ax=ax,
                                            colorbar=False)
    ax.set_title(f"{SELECTED}: test confusion matrix" + (" (row-normalised)" if norm_ else " (counts)"), fontsize=10)
xx = np.arange(len(test_df))
axes[2].plot(xx, test_df["CV macro-F1 (5a)"], "o-", label="10-fold CV (training)")
axes[2].plot(xx, test_df["val. macro-F1"], "s-", label="validation (trained on training)")
axes[2].plot(xx, test_df["test macro-F1"], "D-", label="test (refitted on train + validation)")
axes[2].set_xticks(xx, test_df["model"], rotation=25, fontsize=8); axes[2].set_ylabel("macro-F1")
axes[2].set_title("Estimates across the protocol"); axes[2].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q5_test_evaluation")
plt.show()

# %% [markdown]
# **Final selection.** The model chosen by the frozen rule is reported above together with its test macro-F1 and a
# 95% bootstrap interval over test rows. The test scores of the other candidates are shown for transparency only.
# Agreement between CV, validation and test estimates indicates that the protocol did not leak information; the
# remaining gaps are of the size expected from sampling variability of ≈ 10,000 evaluation rows.
#
# **Limitations and threats to validity.**
# * *Internal validity:* hyperparameter grids were finite and differ in size between families (boosting curves were
#   explored more finely), which favours the more extensively tuned models; all comparisons use one seed for model
#   randomness; the validation partition was used for many diagnostics (not for tuning), so the validation-based
#   comparisons are mildly optimistic.
# * *Statistical conclusion validity:* fold scores are dependent; the paired bootstrap ignores training-set
#   variability and the selection among seven candidates; MCDA weights and the interpretability rubric are
#   judgements (made explicit and stress-tested above).
# * *Construct validity:* macro-F1 at a fixed 0.5 threshold is one operating point; real costs of false positives and
#   false negatives are unknown. MCAR missingness is a simplification — real non-response is usually informative.
# * *External validity:* the 1994 U.S. census extract has a different income distribution from today; the dollar
#   threshold is not inflation-adjusted; `fnlwgt` sampling weights were not used to make estimates
#   population-representative.
# * *Fairness:* sensitive attributes (sex, race) are used as predictors, and Q2 showed large recall gaps between
#   groups; the selected model should not be used for decisions about individuals without a fairness assessment.

# %%
tm = test_df.set_index("model")
macros = {"SelectedModel": SELECTED, "MCDAWinner": MCDA_WINNER, "CVBest": BEST, "CVSecond": SECOND,
          "SelTestF": f"{tm.loc[SELECTED, 'test macro-F1']:.4f}", "SelTestCI": tm.loc[SELECTED, "95% CI"],
          "SelTestAcc": f"{tm.loc[SELECTED, 'accuracy']:.4f}", "SelTestROC": f"{tm.loc[SELECTED, 'ROC-AUC']:.4f}",
          "SelTestPR": f"{tm.loc[SELECTED, 'PR-AUC']:.4f}", "SelTestRecPos": f"{tm.loc[SELECTED, 'recall >50K']:.3f}",
          "SelCV": f"{cv_summary.loc[SELECTED, 'CV macro-F1 mean']:.4f}", "SelCVsd": f"{cv_summary.loc[SELECTED, 'CV macro-F1 sd']:.4f}",
          "SelVal": f"{tm.loc[SELECTED, 'val. macro-F1']:.4f}", "MCDAMargin": f"{scores.iloc[0] - scores.iloc[1]:.3f}",
          "BootB": f"{B:,}"}
r0 = boot_df.iloc[0]
macros.update({"BootDiff": f"{r0['observed difference']:.4f}", "BootLo": f"{r0['95% CI low']:.4f}",
               "BootHi": f"{r0['95% CI high']:.4f}", "BootP": f"{r0['P(difference > 0)']:.3f}"})
for c_label, key in [("Dirichlet around base weights (conc. 50)", "DirBase"), ("uniform Dirichlet(1,...,1)", "DirUni")]:
    macros[f"{key}Share"] = f"{100 * dir_df.loc[MCDA_WINNER, c_label]:.1f}"
for n, key in [("Logistic regression", "LR"), ("Categorical NB", "CNB"), ("k-NN", "KNN"), ("Decision tree", "DT"),
               ("Random forest", "RF"), ("AdaBoost", "Ada"), ("Gradient boosting", "GB")]:
    macros[f"Rob{key}"] = f"{rob_tab.loc[n, 'mean 10-50%']:.4f}"
    macros[f"RobDrop{key}"] = f"{rob_tab.loc[n, 'drop at 30%']:.4f}"
    macros[f"Test{key}F"] = f"{tm.loc[n, 'test macro-F1']:.4f}"
    macros[f"CVTen{key}"] = f"{cv_summary.loc[n, 'CV macro-F1 mean']:.4f}"
    macros[f"MCDA{key}"] = f"{scores[n]:.3f}"
C.write_macros(macros, "q5_macros")
C.save_json(C.collect_environment(), C.MODEL_DIR / "environment.json")
print("Question 5 complete. Selected:", SELECTED)
