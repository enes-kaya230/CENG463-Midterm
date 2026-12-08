# %% [markdown]
# # CENG 463 — Take-Home Midterm | Question 4
# ## Decision Trees, Bagging and Boosting (Adult Census Income)
#
# **Objective:** analyse tree induction, ensemble diversity, and the trade-off between interpretability and
# predictive power.
#
# **Lecture anchors:** Lecture 5 (decision trees, entropy, information gain, Gini impurity), Lab 05 (pre-pruning,
# cost-complexity pruning, plotting a tree, impurity-based vs permutation importance), Lecture 7 and Lab 07 (bias,
# variance and diversity; bagging and OOB evaluation, random subspaces, Random Forest, AdaBoost, gradient boosting).
#
# **Protocol (identical to Question 2):** same de-duplicated data and stratified split (seed 463); every candidate is
# tuned by the *same* stratified 5-fold CV on the training partition with **macro-F1** as the selection metric, then
# refitted on the full training partition and compared on the validation partition. **The test partition is never
# loaded in this notebook**, so no test result can influence tuning.

# %% [markdown]
# ## 0. Setup

# %%
import sys
import time
import warnings
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "ceng463_common.py").exists())
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*class_weight presets.*")
warnings.filterwarnings("ignore", message=".*Some inputs do not have OOB scores.*")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.utils.class_weight import compute_sample_weight

import ceng463_common as C

C.set_plot_style()
np.random.seed(C.SEED)
pd.set_option("display.width", 170)
pd.set_option("display.max_columns", 30)

X, y, parts = C.load_adult_partitions()
Xtr, ytr = X.loc[parts["train"]], y.loc[parts["train"]]
Xva, yva = X.loc[parts["val"]], y.loc[parts["val"]]
cv5 = C.cv_splitter(5)
q2 = C.load_json(C.MODEL_DIR / "q2_frozen_hyperparameters.json")
REF = q2["strongest_non_tree"]
REF_PARAMS = q2["frozen"][REF]["params"]
print(f"Training {len(Xtr):,} | validation {len(Xva):,} | test partition: not loaded")
print(f"Reference (strongest non-tree model of Q2): {REF} {REF_PARAMS}  CV macro-F1 = {q2['frozen'][REF]['cv_macro_f1']:.4f}")

# Representation for all tree models: median imputation + 'Missing' category + one-hot (rare levels pooled).
# Fitted on the training partition only; used for the curve studies below (GridSearchCV refits it per fold).
prep = C.make_tree_preprocessor().fit(Xtr)
Ztr, Zva = prep.transform(Xtr), prep.transform(Xva)
ytr_np, yva_np = ytr.to_numpy(), yva.to_numpy()
feat_names = prep.get_feature_names_out()
pretty = [C.pretty_feature_name(f) for f in feat_names]
print("Tree design matrix:", Ztr.shape)


def mf1(y_true, pred):
    return f1_score(y_true, pred, average="macro")


def fast_mf1(y_true, pred):
    tp = np.sum((y_true == 1) & (pred == 1)); fp = np.sum((y_true == 0) & (pred == 1))
    fn = np.sum((y_true == 1) & (pred == 0)); tn = len(y_true) - tp - fp - fn
    return float(C.macro_f1_from_counts(tp, fp, fn, tn))

# %% [markdown]
# ## 4(a) Models and a consistent protocol
#
# | Model | Tuned hyperparameters (5-fold CV on training, macro-F1) | Imbalance option tuned |
# |---|---|---|
# | Decision tree | criterion, max_depth, min_samples_leaf, ccp_alpha | class_weight ∈ {None, balanced} |
# | Random forest | max_depth, max_features, min_samples_leaf (+ number of trees from the OOB curve) | class_weight ∈ {None, balanced_subsample} |
# | AdaBoost (SAMME, tree base learners) | n_estimators, learning_rate, base-tree depth | balanced sample weights or none |
# | Gradient boosting | n_estimators, learning_rate, max_depth | balanced sample weights or none |
# | Reference: strongest non-tree model of Q2 | frozen from Q2 (same CV protocol) | as tuned in Q2 |
#
# scikit-learn's boosting classifiers accept only `sample_weight`; the shared `ClassWeightedEstimator` wrapper turns
# that into the same `class_weight="balanced"` option the other families have, so imbalance handling is tuned in the
# same way for every model.

# %% [markdown]
# ## 4(b) Single decision tree: impurity criterion and complexity controls

# %%
DT_GRID = {"model__criterion": ["gini", "entropy"],
           "model__max_depth": [3, 4, 5, 6, 8, 10, 12, 16, None],
           "model__min_samples_leaf": [1, 5, 20, 50, 100],
           "model__ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3],
           "model__class_weight": [None, "balanced"]}
dt_gs = GridSearchCV(C.make_classifier("Decision tree"), DT_GRID, scoring=C.CLASSIFICATION_SCORING, refit="f1_macro",
                     cv=cv5, n_jobs=C.N_JOBS, return_train_score=True)
with C.Timer() as t:
    dt_gs.fit(Xtr, ytr)
dt_res = pd.DataFrame(dt_gs.cv_results_)
dt_res["depth_label"] = dt_res["param_model__max_depth"].apply(lambda v: "None" if v is None or pd.isna(v) else str(int(v)))
print(f"{len(dt_res)} configurations x 5 folds in {t.s:.0f}s | best: {dt_gs.best_params_} | CV macro-F1 = {dt_gs.best_score_:.4f}")
DT_BEST = dt_gs.best_params_
best_crit, best_cw = DT_BEST["model__criterion"], DT_BEST["model__class_weight"]

# %%
crit_rows = []
for crit in ["gini", "entropy"]:
    sub = dt_res[dt_res["param_model__criterion"] == crit]
    b = sub["mean_test_f1_macro"].idxmax()
    params = sub.loc[b, "params"]
    m = C.make_classifier("Decision tree", params).fit(Xtr, ytr)
    crit_rows.append({"criterion": crit,
                      "best other settings": C.describe_params({k: v for k, v in params.items() if k != "model__criterion"}),
                      "CV macro-F1": sub.loc[b, "mean_test_f1_macro"], "sd": sub.loc[b, "std_test_f1_macro"],
                      "train macro-F1": sub.loc[b, "mean_train_f1_macro"],
                      "validation macro-F1": mf1(yva, m.predict(Xva)),
                      "leaves": m.named_steps["model"].get_n_leaves(), "depth": m.named_steps["model"].get_depth()})
crit_df = pd.DataFrame(crit_rows)
display(crit_df.round(4))
C.save_table(crit_df, "q4_dt_criterion", float_fmt="{:.4f}", col_format="lp{5.4cm}rrrrrr")

key_cols = ["param_model__max_depth", "param_model__min_samples_leaf", "param_model__ccp_alpha", "param_model__class_weight"]
paired = dt_res.assign(cfg=dt_res[key_cols].map(C.param_label).agg("|".join, axis=1)) \
    .pivot_table(index="cfg", columns="param_model__criterion", values="mean_test_f1_macro")
d = paired["gini"] - paired["entropy"]
print(f"Paired over {len(d)} identical configurations: mean(Gini - entropy) = {d.mean():+.4f}, "
      f"median = {d.median():+.4f}, Gini better in {100 * (d > 0).mean():.0f}% | max |diff| = {d.abs().max():.4f}")

# In scikit-learn, criterion='log_loss' is the same impurity as 'entropy' (Shannon entropy = log loss of the node).
ent_params = crit_df  # noqa: F841 (kept for readability)
p_ent = dt_res.loc[dt_res[dt_res["param_model__criterion"] == "entropy"]["mean_test_f1_macro"].idxmax(), "params"]
t_e = C.make_classifier("Decision tree", p_ent).fit(Xtr, ytr).named_steps["model"].tree_
t_l = C.make_classifier("Decision tree", {**p_ent, "model__criterion": "log_loss"}).fit(Xtr, ytr).named_steps["model"].tree_
same_tree = bool(np.array_equal(t_e.feature, t_l.feature) and np.allclose(t_e.threshold, t_l.threshold))
print("criterion='entropy' and criterion='log_loss' grow identical trees:", same_tree)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
base = dt_res[(dt_res["param_model__min_samples_leaf"] == 1) & (dt_res["param_model__ccp_alpha"] == 0.0) &
              (dt_res["param_model__class_weight"].map(C.param_label) == C.param_label(best_cw))]
order = ["3", "4", "5", "6", "8", "10", "12", "16", "None"]
for crit, g in base.groupby("param_model__criterion"):
    g = g.set_index("depth_label").loc[order]
    line, = axes[0].plot(order, g["mean_test_f1_macro"], "o-", label=f"{crit}: 5-fold CV")
    axes[0].plot(order, g["mean_train_f1_macro"], "s:", color=line.get_color(), label=f"{crit}: training folds")
axes[0].set_xlabel("max_depth (min_samples_leaf=1, ccp_alpha=0)"); axes[0].set_ylabel("macro-F1")
axes[0].set_title("Depth: Gini vs entropy, training vs CV"); axes[0].legend(fontsize=8)

hm = dt_res[(dt_res["param_model__criterion"] == best_crit) & (dt_res["param_model__ccp_alpha"] == DT_BEST["model__ccp_alpha"]) &
            (dt_res["param_model__class_weight"].map(C.param_label) == C.param_label(best_cw))] \
    .pivot_table(index="param_model__min_samples_leaf", columns="depth_label", values="mean_test_f1_macro")[order]
im = axes[1].imshow(hm.to_numpy(), cmap="viridis", aspect="auto")
axes[1].set_xticks(range(len(order)), order); axes[1].set_yticks(range(len(hm.index)), hm.index)
for (i, j), v in np.ndenumerate(hm.to_numpy()):
    axes[1].text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white" if v < hm.to_numpy().mean() else "black")
axes[1].set_xlabel("max_depth"); axes[1].set_ylabel("min_samples_leaf")
axes[1].set_title(f"CV macro-F1 ({best_crit}, ccp_alpha={DT_BEST['model__ccp_alpha']})")
fig.colorbar(im, ax=axes[1], shrink=0.8)

cc = dt_res[(dt_res["param_model__criterion"] == best_crit) & (dt_res["depth_label"] == "None") &
            (dt_res["param_model__class_weight"].map(C.param_label) == C.param_label(best_cw))]
for leaf, g in cc.groupby("param_model__min_samples_leaf"):
    g = g.sort_values("param_model__ccp_alpha")
    axes[2].plot(range(len(g)), g["mean_test_f1_macro"], "o-", label=f"min_samples_leaf={leaf}")
axes[2].set_xticks(range(4), ["0", "1e-4", "3e-4", "1e-3"]); axes[2].set_xlabel("ccp_alpha (max_depth=None)")
axes[2].set_title("Cost-complexity pruning"); axes[2].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q4_dt_tuning")
plt.show()

# %% [markdown]
# ### A small tree and its decision paths
#
# For readability the displayed tree is limited to depth 3 and trained without class weights (leaf values are then
# plain class proportions). Each root-to-leaf path is a conjunctive rule; the table reports its training support and
# the observed share of `>50K` in the training and validation rows reaching the leaf.

# %%
small = C.make_classifier("Decision tree", {"model__criterion": best_crit, "model__max_depth": 3}).fit(Xtr, ytr)
tree3 = small.named_steps["model"]
names3 = [C.pretty_feature_name(f) for f in small.named_steps["prep"].get_feature_names_out()]
fig, ax = plt.subplots(figsize=(19, 7.5))
plot_tree(tree3, feature_names=names3, class_names=C.CLASS_NAMES, filled=True, rounded=True, impurity=True,
          proportion=True, precision=2, fontsize=8, ax=ax)
ax.set_title(f"Depth-3 decision tree ({best_crit}); 'value' = class proportions in the node (training)")
C.savefig(fig, "q4_small_tree")
plt.show()


def leaf_paths(model_tree, names):
    t = model_tree.tree_
    out = {}

    def rec(node, conds):
        if t.children_left[node] == -1:
            out[node] = conds
            return
        f, thr = names[t.feature[node]], t.threshold[node]
        rec(t.children_left[node], conds + [(f, "<=", thr)])
        rec(t.children_right[node], conds + [(f, ">", thr)])

    rec(0, [])
    return out


def cond_text(f, op, thr):
    if "=" in f:  # one-hot indicator: <= 0.5 means "not this level"
        col, lvl = f.split("=", 1)
        return f"{col} {'!=' if op == '<=' else '='} {lvl}"
    return f"{f} {op} {thr:,.1f}"


leaf_tr = pd.Series(tree3.apply(small.named_steps["prep"].transform(Xtr)), index=Xtr.index)
leaf_va = pd.Series(tree3.apply(small.named_steps["prep"].transform(Xva)), index=Xva.index)
path_rows = []
for leaf, conds in leaf_paths(tree3, names3).items():
    in_tr, in_va = leaf_tr == leaf, leaf_va == leaf
    p_tr = ytr[in_tr].mean()
    path_rows.append({"leaf": int(leaf), "decision path": " AND ".join(cond_text(*c) for c in conds),
                      "training rows": int(in_tr.sum()), "share of training": in_tr.mean(),
                      "P(>50K) training": p_tr, "P(>50K) validation": yva[in_va].mean() if in_va.any() else np.nan,
                      "predicted": C.CLASS_NAMES[int(p_tr >= 0.5)]})
paths_df = pd.DataFrame(path_rows).sort_values("training rows", ascending=False)
display(paths_df.round(3))
C.save_table(paths_df, "q4_decision_paths", float_fmt="{:.3f}", col_format="rp{8.2cm}rrrrl")
print(f"Depth-3 tree validation macro-F1: {mf1(yva, small.predict(Xva)):.4f} | "
      f"tuned tree: {mf1(yva, dt_gs.best_estimator_.predict(Xva)):.4f} with {dt_gs.best_estimator_.named_steps['model'].get_n_leaves()} leaves")

# %% [markdown]
# **Interpreting three decision paths** (numbers from the table above):
#
# 1. **Married, at least an academic associate degree, no large capital gain** (`marital_status = Married-civ-spouse`,
#    `capital_gain` <= 5,095.5, `education_num` > 11.5): the largest high-income leaf, about 13% of the training rows,
#    of whom about two thirds earn `>50K`. Marriage (in the census coding usually a male *Husband*) signals a
#    dual-adult household; combined with higher education the majority earns `>50K`.
# 2. **Married, less education, no large capital gain**: the most common married leaf (about 29% of the training rows)
#    predicts `<=50K` although its `>50K` share (about 29%) is above the 24% base rate. The tree is right on average
#    but wrong for a large minority, which is a major source of false negatives.
# 3. **Not married, capital gain above about USD 8,255**: a small (a few hundred rows) but almost pure `>50K` leaf;
#    large realised capital gains are rare and very strong evidence. The neighbouring leaf (gains between about
#    USD 7,140 and 8,255) holds too few rows for a reliable estimate.
#
# The validation shares closely track the training shares in all leaves, so this shallow tree generalises well, but its
# eight leaves cannot express finer interactions (lower macro-F1 than the tuned tree).

# %% [markdown]
# ## 4(c) Random Forest: number of trees, maximum depth and maximum features

# %%
RF_GRID = {"model__n_estimators": [100], "model__max_depth": [12, 20, None],
           "model__max_features": ["sqrt", 0.3, 0.6], "model__min_samples_leaf": [1, 3, 5, 10],
           "model__class_weight": [None, "balanced_subsample"]}
rf_gs = GridSearchCV(C.make_classifier("Random forest"), RF_GRID, scoring=C.CLASSIFICATION_SCORING, refit="f1_macro",
                     cv=cv5, n_jobs=C.N_JOBS, return_train_score=True)
with C.Timer() as t:
    rf_gs.fit(Xtr, ytr)
rf_res = pd.DataFrame(rf_gs.cv_results_)
print(f"RF grid: {len(rf_res)} configurations in {t.s:.0f}s | best {rf_gs.best_params_} | CV macro-F1 = {rf_gs.best_score_:.4f}")
rf_kw = {k.replace("model__", ""): v for k, v in rf_gs.best_params_.items() if k != "model__n_estimators"}
top_rf = rf_res.sort_values("mean_test_f1_macro", ascending=False).head(8)[
    ["params", "mean_test_f1_macro", "std_test_f1_macro", "mean_train_f1_macro"]]
top_rf["params"] = top_rf["params"].apply(lambda p: C.describe_params({k: v for k, v in p.items() if k != "model__n_estimators"}))
display(top_rf.round(4))
C.save_table(top_rf.rename(columns={"params": "configuration", "mean_test_f1_macro": "CV macro-F1",
                                    "std_test_f1_macro": "sd", "mean_train_f1_macro": "train macro-F1"}),
             "q4_rf_top_configs", float_fmt="{:.4f}", col_format="p{8cm}rrr")

# %%
def oob_mf1(forest):
    d = forest.oob_decision_function_[:, 1]
    ok = np.isfinite(d)
    return fast_mf1(ytr_np[ok], (d[ok] >= 0.5).astype(int))


ntree_rows = []
rf_ws = RandomForestClassifier(**rf_kw, warm_start=True, oob_score=True, random_state=C.SEED, n_jobs=C.N_JOBS)
for n in [5, 10, 25, 50, 100, 200, 300, 500]:
    rf_ws.set_params(n_estimators=n).fit(Ztr, ytr_np)
    ntree_rows.append({"n_estimators": n, "train macro-F1": fast_mf1(ytr_np, rf_ws.predict(Ztr)),
                       "OOB macro-F1": oob_mf1(rf_ws), "validation macro-F1": fast_mf1(yva_np, rf_ws.predict(Zva))})
ntree_df = pd.DataFrame(ntree_rows)
display(ntree_df.round(4))
C.save_table(ntree_df, "q4_rf_ntrees", float_fmt="{:.4f}")
best_oob = ntree_df["OOB macro-F1"].max()
RF_N = int(ntree_df.loc[ntree_df["OOB macro-F1"] >= best_oob - 0.002, "n_estimators"].min())
RF_N = max(RF_N, 100)
print(f"Number of trees chosen from the OOB curve (training-side evidence): {RF_N}")

depth_rows = []
for dpt in [2, 4, 6, 8, 10, 12, 16, 20, 25, None]:
    m = RandomForestClassifier(**{**rf_kw, "max_depth": dpt}, n_estimators=200, oob_score=True,
                               random_state=C.SEED, n_jobs=C.N_JOBS).fit(Ztr, ytr_np)
    depth_rows.append({"max_depth": "None" if dpt is None else dpt, "train macro-F1": fast_mf1(ytr_np, m.predict(Ztr)),
                       "OOB macro-F1": oob_mf1(m), "validation macro-F1": fast_mf1(yva_np, m.predict(Zva))})
depth_df = pd.DataFrame(depth_rows)
display(depth_df.round(4))
C.save_table(depth_df, "q4_rf_depth", float_fmt="{:.4f}")

# %% [markdown]
# ### Randomised feature selection, tree correlation and strength
#
# For each `max_features` value a 200-tree forest is grown in two settings: the **classical** random forest (fully grown,
# unweighted trees) and the **tuned** settings of the grid search above. On the validation rows we
# measure the **strength** of the individual trees (mean single-tree macro-F1), their **correlation** (mean pairwise
# Pearson correlation of the trees' predicted probabilities) and the forest's macro-F1. For an average of $B$ trees with
# prediction variance $\sigma^2$ and pairwise correlation $\rho$, $\operatorname{Var} = \rho\sigma^2 + (1-\rho)\sigma^2/B$:
# averaging removes the second term, so only *decorrelation* can reduce the first.

# %%
# Two settings: the classical random forest (fully grown, unweighted trees, as in Breiman 2001) and the settings tuned
# above. Only max_features changes within a setting.
CLASSICAL = {"max_depth": None, "min_samples_leaf": 1, "class_weight": None}
tuned_kw = {k: v for k, v in rf_kw.items() if k != "max_features"}
if tuned_kw == CLASSICAL:  # contrast the classical forest with a regularised, class-weighted one instead
    tuned_kw, second = {"max_depth": None, "min_samples_leaf": 3, "class_weight": "balanced_subsample"}, "regularised"
else:
    second = "tuned"
SETTINGS = {"classical": CLASSICAL, second: tuned_kw}
print({k: C.describe_params(v) for k, v in SETTINGS.items()})
mf_rows = []
n_feat = Ztr.shape[1]
for setting, kw in SETTINGS.items():
    for mf in [1, 2, 4, "sqrt", 0.2, 0.3, 0.45, 0.6, 0.8, 1.0]:
        m = RandomForestClassifier(**kw, max_features=mf, n_estimators=200, oob_score=True,
                                   random_state=C.SEED, n_jobs=C.N_JOBS).fit(Ztr, ytr_np)
        P = np.array([tr.predict_proba(Zva)[:, 1] for tr in m.estimators_])
        corr = np.corrcoef(P)
        k = mf if isinstance(mf, int) else (int(np.sqrt(n_feat)) if mf == "sqrt" else max(1, int(mf * n_feat)))
        mf_rows.append({"setting": setting,
                        "max_features": f"{mf} ({k} of {n_feat})" if not isinstance(mf, int) else f"{mf}",
                        "features per split": k,
                        "train macro-F1": fast_mf1(ytr_np, m.predict(Ztr)), "OOB macro-F1": oob_mf1(m),
                        "validation macro-F1": fast_mf1(yva_np, m.predict(Zva)),
                        "mean single-tree val. macro-F1": np.mean([fast_mf1(yva_np, (p >= 0.5).astype(int)) for p in P]),
                        "mean tree correlation": np.nanmean(corr[np.triu_indices_from(corr, 1)]),
                        "between-tree variance": P.var(axis=0).mean()})
mf_df = pd.DataFrame(mf_rows)
display(mf_df.round(4))
for setting, g in mf_df.groupby("setting", sort=False):
    c = g["mean tree correlation"].to_numpy()
    print(f"{setting}: tree correlation {c[0]:.3f} with 1 feature -> {c[-1]:.3f} with all features | "
          f"monotone increase: {bool(np.all(np.diff(c) >= -0.005))} | highest at "
          f"{g.loc[g['mean tree correlation'].idxmax(), 'max_features']} | best forest at "
          f"{g.loc[g['validation macro-F1'].idxmax(), 'max_features']}")
C.save_table(mf_df.drop(columns=["features per split"]), "q4_rf_max_features", float_fmt="{:.4f}")

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
ax = axes[0, 0]
ax.plot(ntree_df["n_estimators"], ntree_df["train macro-F1"], "s:", label="training")
ax.plot(ntree_df["n_estimators"], ntree_df["OOB macro-F1"], "^-", label="out-of-bag")
ax.plot(ntree_df["n_estimators"], ntree_df["validation macro-F1"], "o-", label="validation")
ax.set_xscale("log"); ax.set_xlabel("number of trees"); ax.set_ylabel("macro-F1")
ax.set_title("Random forest: number of trees (tuned settings)"); ax.legend(fontsize=8)
ax = axes[0, 1]
xd = np.arange(len(depth_df))
for col, st in [("train macro-F1", "s:"), ("OOB macro-F1", "^-"), ("validation macro-F1", "o-")]:
    ax.plot(xd, depth_df[col], st, label=col.replace(" macro-F1", ""))
ax.set_xticks(xd, depth_df["max_depth"].map(str)); ax.set_xlabel("max_depth"); ax.set_ylabel("macro-F1")
ax.set_title("Random forest: maximum depth (tuned settings)"); ax.legend(fontsize=8)
cols = ["validation macro-F1", "mean single-tree val. macro-F1", "mean tree correlation"]
lo, hi = mf_df[cols].min().min() - 0.02, mf_df[cols].max().max() + 0.02
for ax, (setting, g) in zip(axes[1], mf_df.groupby("setting", sort=False)):
    xs = g["features per split"]
    ax.plot(xs, g["validation macro-F1"], "o-", label="forest macro-F1 (validation)")
    ax.plot(xs, g["mean single-tree val. macro-F1"], "s--", label="single-tree macro-F1 (strength)")
    ax.plot(xs, g["mean tree correlation"], "d-.", label="mean pairwise tree correlation")
    ax.set_xscale("log"); ax.set_xlabel("features considered per split (log scale)"); ax.set_ylim(lo, hi)
    ax.set_title(f"max_features, {setting} forest: {C.describe_params(SETTINGS[setting])}", fontsize=9)
axes[1, 0].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q4_rf_curves")
plt.show()

# %% [markdown]
# ### Variance reduction by bagging and random feature selection
#
# Each model is refitted on $R=10$ bootstrap replicates of the training partition (same replicates for all models).
# For every validation row we compute the variance of its predicted probability across replicates; we also report how
# often its predicted class changes, and the spread of macro-F1 across replicates.

# %%
dt_kw = {k.replace("model__", ""): v for k, v in DT_BEST.items()}
R = 10


def _replicate(r, est):
    ii = np.random.default_rng(C.SEED + 1000 + r).integers(0, len(ytr_np), len(ytr_np))
    return clone(est).fit(Ztr[ii], ytr_np[ii]).predict_proba(Zva)[:, 1]


var_models = {
    "single tree, unpruned": DecisionTreeClassifier(criterion=best_crit, class_weight=best_cw, random_state=C.SEED),
    "single tree, tuned": DecisionTreeClassifier(**dt_kw, random_state=C.SEED),
    "bagging (all features per split)": RandomForestClassifier(**{**rf_kw, "max_features": 1.0}, n_estimators=100,
                                                               random_state=C.SEED, n_jobs=1),
    "random forest (tuned max_features)": RandomForestClassifier(**rf_kw, n_estimators=100, random_state=C.SEED, n_jobs=1),
}
var_rows = []
for name, est in var_models.items():
    P = np.array(Parallel(n_jobs=min(R, C.N_JOBS))(delayed(_replicate)(r, est) for r in range(R)))
    preds = (P >= 0.5).astype(int)
    f1s = [fast_mf1(yva_np, p) for p in preds]
    var_rows.append({"model": name, "mean val. macro-F1": np.mean(f1s), "sd across replicates": np.std(f1s),
                     "mean prediction variance": P.var(axis=0).mean(),
                     "rows with unstable class (%)": 100 * np.mean(preds.min(axis=0) != preds.max(axis=0))})
var_df = pd.DataFrame(var_rows)
display(var_df.round(4))
C.save_table(var_df, "q4_variance_study", float_fmt="{:.4f}",
             formatters={"rows with unstable class (%)": lambda v: f"{v:.1f}"})

# %% [markdown]
# **Bagging and random feature selection.** A fully grown tree has low bias but very high variance: refitting it on a
# bootstrap replicate changes the predicted class of many validation rows (variance study). Bagging averages many
# such trees fitted on bootstrap samples, which removes most of the $(1-\rho)\sigma^2/B$ part of the variance, but trees
# grown on bootstrap samples of the *same* data still choose the same strong splits (`relationship`, `capital_gain`,
# `education_num`) near the root, so they remain correlated and the $\rho\sigma^2$ part stays. Restricting each split to
# a random subset of features (`max_features`) forces different trees to use different variables. In the **classical
# forest** (fully grown, unweighted trees; lower-left panel) this lowers the pairwise correlation as fewer features are
# considered, at the price of weaker individual trees, and the forest is best at an intermediate value: the
# strength-correlation trade-off of Breiman (2001). For the **tuned forest** (lower-right panel; settings printed above)
# compare the printed check: when leaves must hold several (class-weighted) rows, trees restricted to a few candidate
# features have impure leaves and predict moderate, similar probabilities, whereas greedy splits over many features give
# purer, more sample-specific leaves, so the between-tree variance grows and the correlation of predicted probabilities
# can *fall* as more features are allowed. Measured correlation thus reflects both shared structure and leaf noise; the
# forest's own validation score is what `max_features` must be tuned on. More trees never hurt validation performance
# (the OOB and validation curves flatten), whereas depth controls the bias of each tree.

# %% [markdown]
# ## 4(d) Boosting: number of estimators and learning rate
#
# To study **every** number of estimators without refitting, each configuration is fitted once per CV fold with the
# maximum number of estimators and evaluated after every boosting stage (`staged_predict_proba`). The preprocessing is
# refitted inside each training fold, as in `GridSearchCV`.

# %%
fold_data = []
for tr_idx, va_idx in cv5.split(Xtr, ytr):
    p_ = C.make_tree_preprocessor().fit(Xtr.iloc[tr_idx])
    fold_data.append((p_.transform(Xtr.iloc[tr_idx]), ytr_np[tr_idx], p_.transform(Xtr.iloc[va_idx]), ytr_np[va_idx]))

ADA_MAX, GB_MAX = 800, 800
ADA_CFGS = [{"lr": lr, "depth": dp, "class_weight": cw} for lr in [0.1, 0.5, 1.0] for dp in [1, 2, 3, 4, 5] for cw in [None, "balanced"]]
GB_CFGS = [{"lr": lr, "depth": dp, "class_weight": cw} for lr in [0.05, 0.1, 0.3] for dp in [2, 3, 5] for cw in [None, "balanced"]]


def make_booster(family, cfg, n_est):
    if family == "AdaBoost":
        return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=cfg["depth"], random_state=C.SEED),
                                  n_estimators=n_est, learning_rate=cfg["lr"], random_state=C.SEED)
    return GradientBoostingClassifier(n_estimators=n_est, learning_rate=cfg["lr"], max_depth=cfg["depth"],
                                      random_state=C.SEED)


def staged_job(family, cfg, n_est, Zf_tr, yf_tr, Zf_va, yf_va):
    sw = None if cfg["class_weight"] is None else compute_sample_weight(cfg["class_weight"], yf_tr)
    est = make_booster(family, cfg, n_est)
    t0 = time.perf_counter()
    est.fit(Zf_tr, yf_tr, sample_weight=sw)
    fit_s = time.perf_counter() - t0

    def curve(Z, yy):
        out = np.full(n_est, np.nan)
        for i, p in enumerate(est.staged_predict_proba(Z)):
            out[i] = fast_mf1(yy, (p[:, 1] >= 0.5).astype(int))
        last = out[~np.isnan(out)][-1]
        return np.where(np.isnan(out), last, out)  # AdaBoost may stop early on a perfect fit

    return curve(Zf_tr, yf_tr), curve(Zf_va, yf_va), fit_s


jobs = [("AdaBoost", i, f) for i in range(len(ADA_CFGS)) for f in range(5)] + \
       [("Gradient boosting", i, f) for i in range(len(GB_CFGS)) for f in range(5)]
cost = {("Gradient boosting", d): 3 + d for d in {c["depth"] for c in GB_CFGS}} | {("AdaBoost", d): d for d in {c["depth"] for c in ADA_CFGS}}
jobs.sort(key=lambda j: -cost[(j[0], (ADA_CFGS if j[0] == "AdaBoost" else GB_CFGS)[j[1]]["depth"])])
with C.Timer() as t:
    outs = Parallel(n_jobs=C.N_JOBS)(
        delayed(staged_job)(fam, (ADA_CFGS if fam == "AdaBoost" else GB_CFGS)[i], ADA_MAX if fam == "AdaBoost" else GB_MAX,
                            *fold_data[f]) for fam, i, f in jobs)
print(f"{len(jobs)} staged boosting fits in {t.s:.0f}s")
curves = {}
for (fam, i, f), (c_tr, c_va, fs) in zip(jobs, outs):
    curves.setdefault((fam, i), {"train": [None] * 5, "val": [None] * 5, "fit_s": [None] * 5})
    curves[(fam, i)]["train"][f], curves[(fam, i)]["val"][f], curves[(fam, i)]["fit_s"][f] = c_tr, c_va, fs

boost_rows = []
for (fam, i), cv_ in curves.items():
    cfg = (ADA_CFGS if fam == "AdaBoost" else GB_CFGS)[i]
    va_ = np.array(cv_["val"]); tr_ = np.array(cv_["train"])
    mean_va = va_.mean(axis=0)
    b = int(np.argmax(mean_va))
    boost_rows.append({"family": fam, "learning_rate": cfg["lr"], "depth": cfg["depth"],
                       "class_weight": str(cfg["class_weight"]), "best n_estimators": b + 1,
                       "CV macro-F1": mean_va[b], "sd": va_[:, b].std(), "train macro-F1": tr_.mean(axis=0)[b],
                       "CV macro-F1 at max n": mean_va[-1], "cfg": i})
boost_df = pd.DataFrame(boost_rows).sort_values(["family", "CV macro-F1"], ascending=[True, False])
display(boost_df.drop(columns="cfg").round(4))
best_boost = {fam: g.iloc[0] for fam, g in boost_df.groupby("family")}
for fam, r in best_boost.items():
    print(f"Best {fam}: lr={r['learning_rate']}, depth={r['depth']}, class_weight={r['class_weight']}, "
          f"n_estimators={r['best n_estimators']} -> CV macro-F1 {r['CV macro-F1']:.4f} (sd {r['sd']:.4f})")
C.save_table(boost_df.drop(columns="cfg"), "q4_boosting_grid", float_fmt="{:.4f}",
             formatters={"learning_rate": lambda v: f"{v:g}"})

# %%
fig, axes = plt.subplots(2, 3, figsize=(17, 9.2))
for col, fam in enumerate(["AdaBoost", "Gradient boosting"]):
    rb = best_boost[fam]
    for (f_, i), cv_ in curves.items():
        cfg = (ADA_CFGS if f_ == "AdaBoost" else GB_CFGS)[i]
        if f_ != fam or cfg["depth"] != rb["depth"] or str(cfg["class_weight"]) != rb["class_weight"]:
            continue
        nn = np.arange(1, len(cv_["val"][0]) + 1)
        va_m = np.mean(cv_["val"], axis=0)
        line, = axes[0, col].plot(nn, va_m, "-", label=f"learning rate {cfg['lr']}: CV")
        axes[0, col].plot(nn, np.mean(cv_["train"], axis=0), ":", color=line.get_color(),
                          label=f"learning rate {cfg['lr']}: training")
        b = int(np.argmax(va_m))
        axes[1, col].plot(nn, va_m, "-", color=line.get_color(), label=f"learning rate {cfg['lr']} (best: {b + 1} stages)")
        axes[1, col].plot(b + 1, va_m[b], "o", color=line.get_color(), ms=7)
    for ax in axes[:, col]:
        ax.set_xscale("log"); ax.set_xlabel("number of estimators (boosting stages, log scale)"); ax.set_ylabel("macro-F1")
    axes[0, col].set_title(f"{fam} (depth {rb['depth']}, class_weight={rb['class_weight']}): CV and training", fontsize=10)
    axes[0, col].legend(fontsize=7)
    axes[1, col].set_ylim(rb["CV macro-F1"] - 0.04, rb["CV macro-F1"] + 0.006); axes[1, col].set_xlim(left=5)
    axes[1, col].set_title(f"{fam}: CV only, zoomed (dot = best number of stages)", fontsize=10)
    axes[1, col].legend(fontsize=8, loc="lower right")
axes[0, 2].plot(ntree_df["n_estimators"], ntree_df["validation macro-F1"], "o-", label="random forest: validation")
axes[0, 2].plot(ntree_df["n_estimators"], ntree_df["train macro-F1"], "s:", label="random forest: training")
axes[0, 2].set_xscale("log"); axes[0, 2].set_xlabel("number of trees (log scale)"); axes[0, 2].set_ylabel("macro-F1")
axes[0, 2].set_title("Bagging for contrast", fontsize=10); axes[0, 2].legend(fontsize=8)
for fam, g in boost_df.groupby("family"):
    by_d = g.groupby("depth")["CV macro-F1"].max()
    axes[1, 2].plot(by_d.index, by_d.to_numpy(), "o-", label=fam)
axes[1, 2].set_xticks(sorted(boost_df["depth"].unique()))
axes[1, 2].set_xlabel("maximum depth of each base tree"); axes[1, 2].set_ylabel("best CV macro-F1 (stages, rate, weights tuned)")
axes[1, 2].set_title("Complexity of the base learners", fontsize=10); axes[1, 2].legend(fontsize=8)
fig.tight_layout()
C.savefig(fig, "q4_boosting_curves")
plt.show()

# %%
# Evidence for the interpretation below: for the best depth and class weighting of each family, how many stages each
# learning rate needs, its best CV score, and how much CV macro-F1 is lost when boosting continues to the last stage.
stage_rows = []
for fam in ["AdaBoost", "Gradient boosting"]:
    rb = best_boost[fam]
    for (f_, i), cv_ in curves.items():
        cfg = (ADA_CFGS if f_ == "AdaBoost" else GB_CFGS)[i]
        if f_ != fam or cfg["depth"] != rb["depth"] or str(cfg["class_weight"]) != rb["class_weight"]:
            continue
        va_m, tr_m = np.mean(cv_["val"], axis=0), np.mean(cv_["train"], axis=0)
        b = int(np.argmax(va_m))
        stage_rows.append({"family": fam, "depth": cfg["depth"], "class_weight": str(cfg["class_weight"]),
                           "learning_rate": cfg["lr"], "best n_estimators": b + 1, "CV at best n": va_m[b],
                           "CV at last stage": va_m[-1], "CV lost after the peak": va_m[b] - va_m[-1],
                           "train at best n": tr_m[b], "train at last stage": tr_m[-1]})
stage_df = pd.DataFrame(stage_rows).sort_values(["family", "learning_rate"])
display(stage_df.round(4))
C.save_table(stage_df, "q4_boosting_stages", float_fmt="{:.4f}", formatters={"learning_rate": lambda v: f"{v:g}"})
top_gb = boost_df[boost_df["family"] == "Gradient boosting"]["CV macro-F1"].nlargest(8)
print(f"Gradient boosting: the 8 best of {int((boost_df['family'] == 'Gradient boosting').sum())} configurations lie "
      f"within {top_gb.iloc[0] - top_gb.iloc[-1]:.4f} macro-F1 (median fold sd "
      f"{boost_df[boost_df['family'] == 'Gradient boosting']['sd'].median():.4f})")
for fam, g in boost_df.groupby("family"):
    by_depth = g.groupby("depth")["CV macro-F1"].max()
    by_lr = g.groupby("learning_rate")["CV macro-F1"].max()
    print(f"{fam}: best CV macro-F1 by depth {by_depth.round(4).to_dict()} | by learning rate {by_lr.round(4).to_dict()}")

# %% [markdown]
# **Sequential error correction vs independent bagged learners.** In a Random Forest every tree is fitted
# *independently* on a bootstrap sample; all trees are deep, low-bias learners and the ensemble reduces variance by
# averaging, so the training score is high from the first few trees and adding trees only stabilises the validation
# score (it never overfits through the number of trees). Boosting fits learners *sequentially*: AdaBoost re-weights
# the training rows so that each new weak learner concentrates on the rows the current ensemble misclassifies, and
# gradient boosting fits each new tree to the negative gradient (pseudo-residuals) of the log-loss. The ensemble
# starts from weak, high-bias learners (stumps or shallow trees) and *reduces bias* stage by stage — the training
# curves rise steadily. The learning rate scales each correction (shrinkage): the smaller the rate, the more stages
# are needed to reach the best CV score (table above). In gradient boosting a large rate peaks after few stages and
# then loses CV macro-F1 while the training score keeps rising, because the later trees fit noise; smaller rates reach
# an equal or slightly better peak much later. AdaBoost loses far less after its peak. The number of estimators is
# therefore a genuine complexity parameter for boosting, to be tuned jointly with the learning rate, but not for
# bagging.

# %%
ada_r, gb_r = best_boost["AdaBoost"], best_boost["Gradient boosting"]
ADA_PARAMS = {"model__class_weight": None if ada_r["class_weight"] == "None" else ada_r["class_weight"],
              "model__estimator__n_estimators": int(ada_r["best n_estimators"]),
              "model__estimator__learning_rate": float(ada_r["learning_rate"]),
              "model__estimator__estimator__max_depth": int(ada_r["depth"])}
GB_PARAMS = {"model__class_weight": None if gb_r["class_weight"] == "None" else gb_r["class_weight"],
             "model__estimator__n_estimators": int(gb_r["best n_estimators"]),
             "model__estimator__learning_rate": float(gb_r["learning_rate"]),
             "model__estimator__max_depth": int(gb_r["depth"])}
ada_full = C.make_classifier("AdaBoost", ADA_PARAMS).fit(Xtr, ytr)
gb_full = C.make_classifier("Gradient boosting", GB_PARAMS).fit(Xtr, ytr)
ada_inner = ada_full.named_steps["model"].estimator_
gb_inner = gb_full.named_steps["model"].estimator_
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].plot(np.arange(1, len(ada_inner.estimator_errors_) + 1), ada_inner.estimator_errors_, lw=1)
axes[0].axhline(0.5, color="k", ls="--", lw=0.8, label="random guessing (0.5)")
axes[0].set_xlabel("boosting stage"); axes[0].set_ylabel("weighted training error of the new learner")
axes[0].set_title("AdaBoost: later learners face harder (re-weighted) rows"); axes[0].legend(fontsize=8)
axes[1].plot(np.arange(1, len(gb_inner.train_score_) + 1), gb_inner.train_score_, lw=1)
axes[1].set_xlabel("boosting stage"); axes[1].set_ylabel("training loss (scikit-learn train_score_)")
axes[1].set_title("Gradient boosting: each tree reduces the remaining loss")
fig.tight_layout()
C.savefig(fig, "q4_boosting_internals")
plt.show()

# %% [markdown]
# ## 4(e) Comparison: macro-F1, accuracy, training/inference cost and feature importance
#
# All five finalised models are refitted on the full training partition. Training time is the wall-clock time of the
# whole pipeline (preprocessing + model) on **one CPU core** (`n_jobs=1`), inference time is the median of five
# `predict_proba` calls on the 9,758 validation rows, reported per 1,000 rows.

# %%
RF_PARAMS = {**rf_gs.best_params_, "model__n_estimators": RF_N}
final_specs = {"Decision tree": ("Decision tree", DT_BEST), "Random forest": ("Random forest", RF_PARAMS),
               "AdaBoost": ("AdaBoost", ADA_PARAMS), "Gradient boosting": ("Gradient boosting", GB_PARAMS),
               f"{REF} (Q2 reference)": (REF, REF_PARAMS)}
cv_info = {"Decision tree": (dt_gs.best_score_, dt_res.loc[dt_gs.best_index_, "std_test_f1_macro"]),
           "Random forest": (rf_gs.best_score_, rf_res.loc[rf_gs.best_index_, "std_test_f1_macro"]),
           "AdaBoost": (ada_r["CV macro-F1"], ada_r["sd"]), "Gradient boosting": (gb_r["CV macro-F1"], gb_r["sd"]),
           f"{REF} (Q2 reference)": (q2["frozen"][REF]["cv_macro_f1"], q2["frozen"][REF]["cv_macro_f1_sd"])}


def model_size(pipe):
    m = pipe.named_steps["model"]
    if isinstance(m, C.ClassWeightedEstimator):  # unwrap only our wrapper (RF.estimator_ is an unfitted template)
        m = m.estimator_
    if hasattr(m, "tree_"):
        return m.tree_.node_count
    if hasattr(m, "estimators_"):
        ests = m.estimators_.ravel() if isinstance(m.estimators_, np.ndarray) else m.estimators_
        return int(sum(e.tree_.node_count for e in ests))
    if hasattr(m, "coef_"):
        return int(m.coef_.size + 1)
    if hasattr(m, "feature_log_prob_"):
        return int(sum(a.size for a in m.feature_log_prob_) + len(m.classes_))
    return int(np.prod(m._fit_X.shape)) if hasattr(m, "_fit_X") else np.nan


fitted, cmp_rows, val_proba = {}, [], {}
for name, (fam, params) in final_specs.items():
    pipe = C.make_classifier(fam, params)
    m, fit_s, inf_ms = C.time_fit_predict(pipe, Xtr, ytr, Xva, n_fit=1, n_pred=5)
    fitted[name] = m
    proba = m.predict_proba(Xva)[:, 1]
    val_proba[name] = proba
    met = C.clf_metrics(yva, m.predict(Xva), proba)
    cmp_rows.append({"model": name, "CV macro-F1": cv_info[name][0], "CV sd": cv_info[name][1],
                     "val. macro-F1": met["macro_f1"], "val. accuracy": met["accuracy"],
                     "balanced acc.": met["balanced_accuracy"], "ROC-AUC": met["roc_auc"], "PR-AUC": met["pr_auc"],
                     "recall >50K": met["recall_pos"], "train time (s)": fit_s, "inference (ms/1k rows)": inf_ms,
                     "nodes / parameters": model_size(m)})
cmp_df = pd.DataFrame(cmp_rows)
display(cmp_df.round(4))
C.save_table(cmp_df, "q4_model_comparison", float_fmt="{:.4f}",
             formatters={"train time (s)": lambda v: f"{v:.2f}", "inference (ms/1k rows)": lambda v: f"{v:.2f}",
                         "nodes / parameters": lambda v: "--" if pd.isna(v) else f"{int(v):,}"})
pd.DataFrame(val_proba, index=Xva.index).to_csv(C.TAB_DIR / "q4_validation_probabilities.csv")

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
xx = np.arange(len(cmp_df))
axes[0].bar(xx - 0.2, cmp_df["val. macro-F1"], 0.4, label="validation macro-F1")
axes[0].bar(xx + 0.2, cmp_df["val. accuracy"], 0.4, label="validation accuracy")
axes[0].errorbar(xx - 0.2, cmp_df["CV macro-F1"], yerr=cmp_df["CV sd"], fmt="k_", ms=14, capsize=3, label="CV macro-F1 ± sd")
axes[0].set_ylim(0.6, 0.92); axes[0].set_xticks(xx, cmp_df["model"].str.replace(" (Q2 reference)", "\n(Q2 ref.)", regex=False), fontsize=8)
axes[0].legend(fontsize=8, loc="lower right"); axes[0].set_title("Predictive performance")
axes[1].scatter(cmp_df["train time (s)"], cmp_df["inference (ms/1k rows)"], s=60)
for _, r in cmp_df.iterrows():
    axes[1].annotate(f"{r['model'].replace(' (Q2 reference)', '')}\nmacro-F1 {r['val. macro-F1']:.3f}",
                     (r["train time (s)"], r["inference (ms/1k rows)"]), fontsize=7, xytext=(5, 3), textcoords="offset points")
axes[1].set_xscale("log"); axes[1].set_yscale("log")
axes[1].set_xlabel("training time, 1 core (s, log)"); axes[1].set_ylabel("inference time (ms per 1,000 rows, log)")
axes[1].set_title("Computational cost")
fig.tight_layout()
C.savefig(fig, "q4_model_comparison")
plt.show()

# %% [markdown]
# ### Built-in (impurity, MDI) importance vs permutation importance on held-out validation data
#
# *MDI* sums the weighted impurity decrease of every split on a feature, computed on the **training** data during
# fitting; for one-hot encoded variables we add the importances of all indicator columns of the same original
# variable. *Permutation importance* shuffles one **raw** column of the validation partition (before the pipeline, so
# all its indicator columns move together) and records the drop of validation macro-F1 (10 repeats).

# %%
TREE_MODELS = ["Decision tree", "Random forest", "AdaBoost", "Gradient boosting"]


def mdi_by_feature(pipe, features=None):
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["model"].feature_importances_, index=names)
    return imp.groupby([C.original_feature_of(n, features) for n in names]).sum()


pi_res, imp_tables = {}, []
for name in fitted:
    with C.Timer() as t:
        pi = permutation_importance(fitted[name], Xva, yva, scoring="f1_macro", n_repeats=10,
                                    random_state=C.SEED, n_jobs=C.N_JOBS)
    pi_res[name] = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=Xva.columns)
    row = pd.DataFrame({"model": name, "feature": Xva.columns, "permutation (val. macro-F1 drop)": pi.importances_mean,
                        "permutation sd": pi.importances_std})
    if name in TREE_MODELS:
        mdi = mdi_by_feature(fitted[name])
        row["MDI share (training)"] = row["feature"].map(mdi).to_numpy()
    imp_tables.append(row)
    print(f"permutation importance for {name}: {t.s:.0f}s")
imp_long = pd.concat(imp_tables, ignore_index=True)

agree_rows = []
for name in TREE_MODELS:
    r = imp_long[imp_long.model == name]
    rho = spearmanr(r["MDI share (training)"], r["permutation (val. macro-F1 drop)"]).statistic
    top_mdi = r.nlargest(3, "MDI share (training)")["feature"].tolist()
    top_pi = r.nlargest(3, "permutation (val. macro-F1 drop)")["feature"].tolist()
    fn = r.set_index("feature")
    agree_rows.append({"model": name, "Spearman rank corr.": rho, "top-3 by MDI": ", ".join(top_mdi),
                       "top-3 by permutation": ", ".join(top_pi),
                       "fnlwgt MDI rank": int(fn["MDI share (training)"].rank(ascending=False)["fnlwgt"]),
                       "fnlwgt permutation rank": int(fn["permutation (val. macro-F1 drop)"].rank(ascending=False)["fnlwgt"])})
agree_df = pd.DataFrame(agree_rows)
display(agree_df.round(3))
C.save_table(agree_df, "q4_importance_agreement", float_fmt="{:.3f}", col_format="lrp{4.2cm}p{4.2cm}rr")
wide = imp_long.pivot_table(index="feature", columns="model", values=["MDI share (training)", "permutation (val. macro-F1 drop)"])
display(wide.round(4))
imp_long.to_csv(C.TAB_DIR / "q4_importances_long.csv", index=False)

# %%
fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
for j, name in enumerate(TREE_MODELS):
    r = imp_long[imp_long.model == name].set_index("feature")
    order_f = r["permutation (val. macro-F1 drop)"].sort_values().index
    axes[0, j].barh(order_f, r.loc[order_f, "MDI share (training)"], color="tab:orange")
    axes[0, j].set_title(f"{name}\nMDI share (training data)", fontsize=10)
    axes[1, j].barh(order_f, r.loc[order_f, "permutation (val. macro-F1 drop)"],
                    xerr=r.loc[order_f, "permutation sd"], color="tab:blue")
    axes[1, j].set_title("permutation: drop of validation macro-F1", fontsize=10)
    axes[1, j].axvline(0, color="k", lw=0.8)
    for ax in axes[:, j]:
        ax.tick_params(axis="y", labelsize=8)
fig.suptitle("Built-in vs permutation importance (features ordered by permutation importance)", y=1.01)
fig.tight_layout()
C.savefig(fig, "q4_importance_comparison")
plt.show()

# %% [markdown]
# ### When can feature importance mislead? Two controlled demonstrations
#
# **Case 1 — high-cardinality / continuous features attract impurity importance.** We add two features that are pure
# noise by construction (a standard-normal number and a random 20-level category, generated independently of
# everything) to the training and validation partitions and refit the tree models with the same hyperparameters.

# %%
def add_noise(df, seed):
    r = np.random.default_rng(seed)
    out = df.copy()
    out["noise_continuous"] = r.normal(size=len(df))
    out["noise_categorical"] = r.integers(0, 20, len(df)).astype(str)
    out["noise_categorical"] = out["noise_categorical"].astype(object)
    return out


Xtr_n, Xva_n = add_noise(Xtr, C.SEED + 11), add_noise(Xva, C.SEED + 12)
NUM_N, CAT_N = C.ADULT_NUM + ["noise_continuous"], C.ADULT_CAT + ["noise_categorical"]
FEATS_N = NUM_N + CAT_N
noise_specs = {"Decision tree (unpruned)": DecisionTreeClassifier(criterion=best_crit, random_state=C.SEED),
               "Decision tree (tuned)": DecisionTreeClassifier(**dt_kw, random_state=C.SEED),
               "Random forest (tuned)": RandomForestClassifier(**rf_kw, n_estimators=RF_N, random_state=C.SEED, n_jobs=C.N_JOBS),
               "Gradient boosting (tuned)": clone(gb_full.named_steps["model"])}
noise_rows = []
for name, est in noise_specs.items():
    pipe = Pipeline([("prep", C.make_tree_preprocessor(NUM_N, CAT_N)), ("model", est)]).fit(Xtr_n, ytr)
    mdi = mdi_by_feature(pipe, FEATS_N)
    pi = permutation_importance(pipe, Xva_n, yva, scoring="f1_macro", n_repeats=10, random_state=C.SEED, n_jobs=C.N_JOBS)
    pi_s = pd.Series(pi.importances_mean, index=Xva_n.columns)
    for f in ["noise_continuous", "noise_categorical", "fnlwgt"]:
        noise_rows.append({"model": name, "feature": f, "MDI share": mdi[f],
                           "MDI rank (of 15)": int(mdi.rank(ascending=False)[f]),
                           "permutation drop": pi_s[f], "permutation rank (of 15)": int(pi_s.rank(ascending=False)[f])})
noise_df = pd.DataFrame(noise_rows)
display(noise_df.round(4))
C.save_table(noise_df, "q4_noise_importance", float_fmt="{:.4f}")

# %% [markdown]
# **Case 2 — correlated (redundant) features share or hide importance.** `relationship`, `marital_status` and `sex` are
# strongly associated (Cramér's V up to 0.65 in Q1). Permuting one of them alone barely hurts a model that can recover
# the information from the others, so each looks unimportant; permuting the **group** jointly (same permutation for the
# three columns) reveals how much the model relies on the shared information.

# %%
GROUP = ["relationship", "marital_status", "sex"]


def group_permutation_drop(model, Xv, yv, cols, n_repeats=10, seed=C.SEED):
    base_s = mf1(yv, model.predict(Xv))
    rng = np.random.default_rng(seed)
    drops = []
    for _ in range(n_repeats):
        perm = rng.permutation(len(Xv))
        Xp = Xv.copy()
        Xp[cols] = Xv[cols].iloc[perm].to_numpy()
        drops.append(base_s - mf1(yv, model.predict(Xp)))
    return float(np.mean(drops)), float(np.std(drops))


grp_rows = []
for name in fitted:
    ind = pi_res[name].loc[GROUP, "mean"]
    g_mean, g_sd = group_permutation_drop(fitted[name], Xva, yva, GROUP)
    row = {"model": name, **{f"PI {c}": ind[c] for c in GROUP}, "sum of individual PI": ind.sum(),
           "joint PI of the group": g_mean, "joint sd": g_sd}
    if name in TREE_MODELS:
        mdi = mdi_by_feature(fitted[name])
        row.update({f"MDI {c}": mdi[c] for c in GROUP})
    grp_rows.append(row)
grp_df = pd.DataFrame(grp_rows)
display(grp_df.round(4))
C.save_table(grp_df.drop(columns=[c for c in grp_df.columns if c.startswith("MDI")]), "q4_group_permutation",
             float_fmt="{:.4f}")
C.save_table(grp_df[["model"] + [c for c in grp_df.columns if c.startswith("MDI")]].dropna(), "q4_group_mdi",
             float_fmt="{:.4f}")

# %% [markdown]
# **Why importance can mislead (evidence above).**
#
# 1. **MDI is biased towards features with many possible split points and is computed on the training data.** In
#    the unpruned tree the two pure-noise attributes receive clearly non-zero impurity importance and outrank most real
#    predictors, although permuting them on validation data changes nothing (their drops are zero or slightly
#    negative). Regularisation shrinks the effect (the tuned tree gives them almost nothing) but the deep trees of the
#    forest still credit them. The sampling weight `fnlwgt`, essentially uncorrelated with income (Q1), behaves like
#    noise: a middle MDI rank in the deep-tree models but one of the last ranks by permutation. MDI measures how much
#    a feature was *used to fit the training data*, including noise; permutation importance on held-out data measures
#    what the model *needs to generalise*.
# 2. **Redundant features hide or split importance.** Which member of the redundant group gets the credit depends on
#    the model. The single tree and gradient boosting route almost all of the shared information through
#    `marital_status`: its own drop is about as large as the joint drop, and `relationship` and `sex` look unimportant
#    although they carry much of the same information. Models that use all three (Categorical NB, which adds their
#    evidence, and the random forest, whose random feature subsets force it to use substitutes) can replace one by
#    another, so permuting one alone costs little and the joint drop exceeds the sum of the individual drops (compare
#    the columns of the table). MDI shows the same arbitrariness: the shares given to `relationship` differ by orders
#    of magnitude between models. Neither number is the "effect" of one variable.
# 3. Further cautions: one-hot encoding spreads a variable's MDI over its levels (we aggregate them); importance is
#    model-specific, not causal; and permutation creates unrealistic rows when features are dependent (e.g. a
#    *Husband* who is *Female*).

# %%
frozen = {"Decision tree": {"params": {k: v for k, v in DT_BEST.items()}, "cv_macro_f1": float(dt_gs.best_score_),
                            "cv_macro_f1_sd": float(cv_info["Decision tree"][1])},
          "Random forest": {"params": RF_PARAMS, "cv_macro_f1": float(rf_gs.best_score_),
                            "cv_macro_f1_sd": float(cv_info["Random forest"][1])},
          "AdaBoost": {"params": ADA_PARAMS, "cv_macro_f1": float(ada_r["CV macro-F1"]), "cv_macro_f1_sd": float(ada_r["sd"])},
          "Gradient boosting": {"params": GB_PARAMS, "cv_macro_f1": float(gb_r["CV macro-F1"]),
                                "cv_macro_f1_sd": float(gb_r["sd"])}}
for v in frozen.values():
    v["params"] = {k: (p.item() if isinstance(p, (np.integer, np.floating)) else p) for k, p in v["params"].items()}
C.save_json({"frozen": frozen, "reference": REF}, C.MODEL_DIR / "q4_frozen_hyperparameters.json")

cm = cmp_df.set_index("model")
macros = {"DTCrit": best_crit, "DTDepth": str(DT_BEST["model__max_depth"]), "DTLeaf": str(DT_BEST["model__min_samples_leaf"]),
          "DTCcp": f"{DT_BEST['model__ccp_alpha']:g}", "DTCw": str(best_cw), "GiniMinusEntropy": f"{d.mean():+.4f}",
          "GiniBetterPct": f"{100 * (d > 0).mean():.0f}", "LogLossSame": "identical" if same_tree else "different",
          "RFN": str(RF_N), "RFMaxFeat": str(rf_kw["max_features"]), "RFDepth": str(rf_kw["max_depth"]),
          "RFLeaf": str(rf_kw["min_samples_leaf"]), "RFCw": str(rf_kw["class_weight"]),
          "AdaN": str(ADA_PARAMS["model__estimator__n_estimators"]), "AdaLR": f"{ADA_PARAMS['model__estimator__learning_rate']:g}",
          "AdaDepth": str(ADA_PARAMS["model__estimator__estimator__max_depth"]), "AdaCw": str(ADA_PARAMS["model__class_weight"]),
          "GBN": str(GB_PARAMS["model__estimator__n_estimators"]), "GBLR": f"{GB_PARAMS['model__estimator__learning_rate']:g}",
          "GBDepth": str(GB_PARAMS["model__estimator__max_depth"]), "GBCw": str(GB_PARAMS["model__class_weight"]),
          "RefModel": REF}
for key, name in [("DT", "Decision tree"), ("RF", "Random forest"), ("Ada", "AdaBoost"), ("GB", "Gradient boosting"),
                  ("Ref", f"{REF} (Q2 reference)")]:
    macros[f"Q4{key}ValF"] = f"{cm.loc[name, 'val. macro-F1']:.4f}"
    macros[f"Q4{key}ValAcc"] = f"{cm.loc[name, 'val. accuracy']:.4f}"
    macros[f"Q4{key}CV"] = f"{cm.loc[name, 'CV macro-F1']:.4f}"
    macros[f"Q4{key}Fit"] = f"{cm.loc[name, 'train time (s)']:.1f}"
    macros[f"Q4{key}Inf"] = f"{cm.loc[name, 'inference (ms/1k rows)']:.1f}"
vs = var_df.set_index("model")["rows with unstable class (%)"]
macros["UnstableTree"] = f"{vs['single tree, unpruned']:.1f}"
macros["UnstableRF"] = f"{vs['random forest (tuned max_features)']:.1f}"
macros["UnstableBag"] = f"{vs['bagging (all features per split)']:.1f}"
mfc = mf_df[mf_df["setting"] == "classical"].set_index("features per split")["mean tree correlation"]
macros["CorrMin"] = f"{mfc.min():.2f}"; macros["CorrMax"] = f"{mfc.max():.2f}"
macros = {k.replace("4", "Four"): v for k, v in macros.items()}
C.write_macros(macros, "q4_macros")
print("Question 4 complete.")
