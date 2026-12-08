"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be *identical* across the five questions lives here:

* paths and the global random seed,
* loading / cleaning of the two real datasets (Adult Census Income, Ames Housing),
* the fixed, stratified train / validation / test partition of the classification data,
* leakage-safe preprocessing pipelines (every learned statistic is fitted inside a
  scikit-learn ``Pipeline``, i.e. on the training data or training fold only),
* metric helpers and writers for figures, LaTeX tables and LaTeX macros.

The notebooks import this module, so a design decision (e.g. how rare categories
are encoded) is made once and applied consistently in Questions 1, 2, 4 and 5.
"""
from __future__ import annotations

import json
import os
import platform
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Paths and reproducibility
# ----------------------------------------------------------------------------
SEED = 463  # course convention (CENG 463); used for every split, fold and model
ROOT = Path(__file__).resolve().parents[1]
# Smoke-test mode (environment variable CENG463_SMOKE=1): runs every notebook end-to-end on a
# small random subsample of each partition and writes to results_smoke/. Used only to test the
# code quickly; no reported number comes from this mode.
SMOKE = os.environ.get("CENG463_SMOKE") == "1"
DATA_RAW = ROOT / "data" / "raw"
SPLIT_DIR = ROOT / "data" / "splits"
RESULTS = ROOT / ("results_smoke" if SMOKE else "results")
FIG_DIR = RESULTS / "figures"
TAB_DIR = RESULTS / "tables"
MODEL_DIR = RESULTS / "models"
LOG_DIR = RESULTS / "logs"
for _d in (DATA_RAW, SPLIT_DIR, FIG_DIR, TAB_DIR, MODEL_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Number of parallel workers. Leave a few logical cores free for the OS.
N_JOBS = max(1, (os.cpu_count() or 2) - 4)


def cv_splitter(n_splits: int = 5, seed: int = SEED) -> StratifiedKFold:
    """The single stratified K-fold splitter used for all classification tuning."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


# ----------------------------------------------------------------------------
# Plot / table / macro writers
# ----------------------------------------------------------------------------
def set_plot_style() -> None:
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.figsize": (7.5, 4.5), "figure.dpi": 100, "axes.grid": True,
        "grid.alpha": 0.25, "axes.spines.top": False, "axes.spines.right": False,
        "savefig.bbox": "tight", "font.size": 10, "axes.titlesize": 11,
        "legend.fontsize": 9,
    })


def savefig(fig, name: str) -> None:
    """Save a figure as vector PDF (for LaTeX) and PNG (for quick viewing)."""
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")


_LATEX_PAIRS = {"<=": r"$\leq$", ">=": r"$\geq$", "!=": r"$\neq$"}
_LATEX_CHARS = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
                "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
                "^": r"\textasciicircum{}", "<": r"$<$", ">": r"$>$",
                "≤": r"$\leq$", "≥": r"$\geq$", "≠": r"$\neq$", "±": r"$\pm$",
                "×": r"$\times$", "−": r"$-$", "–": "--", "—": "---",
                "→": r"$\rightarrow$", "…": r"\ldots{}", "≈": r"$\approx$"}


def _latex_escape(text: str) -> str:
    """Escape a cell for LaTeX; maps <=, >=, != and common Unicode symbols to math."""
    s, out, i = str(text), [], 0
    while i < len(s):
        if s[i:i + 2] in _LATEX_PAIRS:
            out.append(_LATEX_PAIRS[s[i:i + 2]])
            i += 2
            continue
        out.append(_LATEX_CHARS.get(s[i], s[i]))
        i += 1
    return "".join(out)


def save_table(df: pd.DataFrame, name: str, index: bool = False,
               float_fmt: str = "{:.3f}", col_format: str | None = None,
               formatters: dict | None = None) -> None:
    """Write ``df`` to CSV and to a booktabs ``tabular`` snippet for \\input in LaTeX.

    Only the tabular environment is written; captions/labels live in the report so
    that the narrative controls numbering. All cell text is LaTeX-escaped.
    """
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    out = df.reset_index() if index else df.copy()
    formatters = formatters or {}

    def fmt(col, v):
        if col in formatters:
            return formatters[col](v)
        if isinstance(v, (float, np.floating)):
            return "--" if np.isnan(v) else float_fmt.format(v)
        if isinstance(v, (int, np.integer)):
            return f"{int(v):,}"
        return _latex_escape(v)

    cols = list(out.columns)
    if col_format is None:
        col_format = "".join("r" if pd.api.types.is_numeric_dtype(out[c]) else "l" for c in cols)
    lines = [rf"\begin{{tabular}}{{{col_format}}}", r"\toprule",
             " & ".join(_latex_escape(c) for c in cols) + r" \\", r"\midrule"]
    for _, row in out.iterrows():
        lines.append(" & ".join(fmt(c, row[c]) for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_macros(macros: dict, name: str) -> None:
    """Write ``\\newcommand`` macros so the report quotes numbers produced by code."""
    lines = [f"% Auto-generated by the analysis code ({name}). Do not edit by hand."]
    for key, value in macros.items():
        if not re.fullmatch(r"[A-Za-z]+", key):
            raise ValueError(f"LaTeX macro names must be letters only: {key}")
        lines.append(rf"\newcommand{{\{key}}}{{{_latex_escape(value)}}}")
    (TAB_DIR / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fmt_int(n) -> str:
    return f"{int(n):,}"


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class Timer:
    """Context manager measuring wall-clock seconds (``with Timer() as t: ...; t.s``)."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self._t0
        return False


# ----------------------------------------------------------------------------
# Classification dataset: Adult Census Income (UCI; OpenML data_id = 1590)
# ----------------------------------------------------------------------------
ADULT_OPENML_ID = 1590
ADULT_CSV = DATA_RAW / "adult_openml1590.csv"
ADULT_RENAME = {"education-num": "education_num", "marital-status": "marital_status",
                "capital-gain": "capital_gain", "capital-loss": "capital_loss",
                "hours-per-week": "hours_per_week", "native-country": "native_country",
                "class": "income"}
ADULT_NUM = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
ADULT_CAT = ["workclass", "marital_status", "occupation", "relationship", "race", "sex",
             "native_country"]
ADULT_FEATURES = ADULT_NUM + ADULT_CAT
CLASS_NAMES = ["<=50K", ">50K"]
MIN_CAT_FREQ = 30  # categories seen < 30 times in a training (fold) are pooled


def load_adult_raw() -> pd.DataFrame:
    """Return the raw Adult table (48,842 rows). Downloads once from OpenML and caches a CSV."""
    if not ADULT_CSV.exists():
        from sklearn.datasets import fetch_openml
        bunch = fetch_openml(data_id=ADULT_OPENML_ID, as_frame=True,
                             data_home=str(DATA_RAW / "openml_cache"))
        bunch.frame.to_csv(ADULT_CSV, index=False)
    # Only empty cells are missing; no legitimate category string is treated as NA.
    return pd.read_csv(ADULT_CSV, keep_default_na=False, na_values=[""])


def prepare_adult(raw: pd.DataFrame, drop_duplicates: bool = True):
    """Clean the raw table and return ``(X, y, info)``.

    Decisions (justified in Question 1):
    * column names converted to snake_case; string values stripped;
    * target ``y = 1`` for income ``>50K`` and ``0`` for ``<=50K``;
    * exact duplicate records removed *before* splitting so that an identical
      record cannot appear in both training and test partitions;
    * ``education`` dropped because it is a one-to-one relabelling of ``education_num``.
    The original row number is kept as the index (``row_id``) for traceability.
    """
    df = raw.rename(columns=ADULT_RENAME).copy()
    df.index = pd.RangeIndex(len(df), name="row_id")
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].astype("object").where(df[c].isna(), df[c].astype(str).str.strip())
    df["income"] = df["income"].str.replace(".", "", regex=False)
    info = {"n_raw": len(df)}
    if drop_duplicates:
        dup_mask = df.duplicated(keep="first")
        info["n_duplicates_removed"] = int(dup_mask.sum())
        df = df.loc[~dup_mask]
    y = (df["income"] == ">50K").astype(int).rename("y")
    X = df[ADULT_FEATURES].copy()
    for c in ADULT_CAT:
        X[c] = X[c].astype("object")
    for c in ADULT_NUM:
        X[c] = X[c].astype(float)
    info["n_clean"] = len(X)
    return X, y, info


def adult_split(X: pd.DataFrame, y: pd.Series, seed: int = SEED):
    """Stratified 60/20/20 train/validation/test split (fixed seed).

    Returns a dict with keys ``train``, ``val``, ``test`` mapping to index arrays
    of ``row_id`` values. The test partition is sealed until Question 5(e).
    """
    idx = X.index.to_numpy()
    dev_idx, test_idx = train_test_split(idx, test_size=0.20, random_state=seed,
                                         stratify=y.loc[idx])
    train_idx, val_idx = train_test_split(dev_idx, test_size=0.25, random_state=seed,
                                          stratify=y.loc[dev_idx])
    parts = {"train": np.sort(train_idx), "val": np.sort(val_idx), "test": np.sort(test_idx)}
    assert len(set(parts["train"]) & set(parts["val"])) == 0
    assert len(set(parts["train"]) & set(parts["test"])) == 0
    assert len(set(parts["val"]) & set(parts["test"])) == 0
    assert sum(len(v) for v in parts.values()) == len(idx)
    return parts


def load_adult_partitions():
    """Convenience loader used by Questions 2, 4 and 5 (identical data and split as Q1).

    Returns ``(X, y, parts)``. The split file written in Q1 is used to *verify* that
    the deterministic split has not changed.
    """
    X, y, _ = prepare_adult(load_adult_raw())
    parts = adult_split(X, y)
    split_file = SPLIT_DIR / "adult_split_seed463.csv"
    if split_file.exists():
        saved = pd.read_csv(split_file)
        for name, ids in parts.items():
            assert np.array_equal(np.sort(saved.loc[saved.partition == name, "row_id"].to_numpy()), ids), \
                f"Split mismatch for {name}: rerun Question 1"
    if SMOKE:  # code test only: keep a small stratified-by-chance subsample of every partition
        rng = np.random.default_rng(SEED)
        parts = {k: np.sort(rng.choice(v, size=min(len(v), 3000 if k == "train" else 1500), replace=False))
                 for k, v in parts.items()}
    return X, y, parts


# ----------------------------------------------------------------------------
# Leakage-safe preprocessing (every statistic is learned in .fit on training data)
# ----------------------------------------------------------------------------
def make_onehot(min_frequency: int = MIN_CAT_FREQ) -> OneHotEncoder:
    """One-hot encoder that pools rare categories and maps unseen ones to the pool."""
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=min_frequency,
                         sparse_output=False)


def _cat_onehot_pipeline() -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                     ("onehot", make_onehot())])


def make_linear_preprocessor(scale: bool = True, num_cols=None, cat_cols=None) -> ColumnTransformer:
    """For Logistic Regression, k-NN and Gaussian NB: median imputation + z-scaling
    for numeric columns, explicit 'Missing' category + one-hot for categorical columns."""
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler() if scale else "passthrough")])
    return ColumnTransformer([("num", num, list(num_cols or ADULT_NUM)),
                              ("cat", _cat_onehot_pipeline(), list(cat_cols or ADULT_CAT))])


def make_tree_preprocessor(num_cols=None, cat_cols=None) -> ColumnTransformer:
    """For trees/ensembles: no scaling (split thresholds are invariant to monotone
    rescaling), but imputation and one-hot encoding are still required by scikit-learn."""
    num = SimpleImputer(strategy="median")
    return ColumnTransformer([("num", num, list(num_cols or ADULT_NUM)),
                              ("cat", _cat_onehot_pipeline(), list(cat_cols or ADULT_CAT))])


class SafeOrdinalEncoder(TransformerMixin, BaseEstimator):
    """Integer codes for Categorical Naive Bayes.

    Codes ``1..K`` are the categories seen during ``fit``; code ``0`` is reserved for
    categories that were *not* seen during fit (e.g. a rare country present only in
    validation data). ``MissingAwareCategoricalNB`` skips code 0, so an unknown
    category contributes no evidence at all.
    """

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.categories_ = [np.array(sorted(pd.unique(X.iloc[:, j].astype(str))))
                            for j in range(X.shape[1])]
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros(X.shape, dtype=np.int64)
        for j, cats in enumerate(self.categories_):
            mapping = {c: i + 1 for i, c in enumerate(cats)}
            out[:, j] = X.iloc[:, j].astype(str).map(mapping).fillna(0).astype(np.int64).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


class ZeroAwareQuantileBinner(TransformerMixin, BaseEstimator):
    """Quantile discretiser that keeps an exact zero as its own bin.

    Plain quantile binning collapses zero-inflated variables (``capital_gain`` is 0
    for >90% of people) into a single bin and destroys their signal. Here, if at
    least ``zero_share`` of the *training* values are exactly 0, zeros get their own
    bin and the positive values are split into ``n_bins - 1`` quantile bins;
    otherwise ordinary quantile bins are used. Observed values receive codes
    ``1..n_bins``; code ``0`` is reserved for missing values (NaN), which
    ``MissingAwareCategoricalNB`` skips. Bin edges are learned in ``fit`` only;
    values outside the training range fall into the first/last bin.
    """

    def __init__(self, n_bins: int = 10, zero_share: float = 0.25):
        self.n_bins = n_bins
        self.zero_share = zero_share

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.edges_, self.zero_bin_ = [], []
        for j in range(X.shape[1]):
            col = X[:, j]
            col = col[~np.isnan(col)]
            zero_bin = len(col) > 0 and np.mean(col == 0) >= self.zero_share
            vals = col[col > 0] if zero_bin else col
            k = self.n_bins - 1 if zero_bin else self.n_bins
            qs = np.quantile(vals, np.linspace(0, 1, k + 1)[1:-1]) if len(vals) and k > 1 else np.array([])
            self.edges_.append(np.unique(qs))
            self.zero_bin_.append(bool(zero_bin))
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        out = np.zeros(X.shape, dtype=np.int64)
        for j, (edges, zero_bin) in enumerate(zip(self.edges_, self.zero_bin_)):
            col = X[:, j]
            codes = np.searchsorted(edges, col, side="right")
            codes = np.where(col == 0, 0, codes + 1) if zero_bin else codes
            out[:, j] = np.where(np.isnan(col), 0, codes + 1)
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = [f"x{j}" for j in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def make_nb_categorical_preprocessor(n_bins: int = 10, num_cols=None, cat_cols=None) -> ColumnTransformer:
    """Compatible representation for Categorical NB: numeric columns are discretised
    into ``n_bins`` training-quantile bins (zero kept as its own bin for zero-inflated
    variables; a missing number gets code 0 and is skipped by the classifier);
    categorical columns become integer codes, with an explicit 'Missing' level where
    missingness was observed in training and code 0 for levels never seen in training."""
    num = Pipeline([("bin", ZeroAwareQuantileBinner(n_bins=n_bins))])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                    ("codes", SafeOrdinalEncoder())])
    return ColumnTransformer([("num", num, list(num_cols or ADULT_NUM)),
                              ("cat", cat, list(cat_cols or ADULT_CAT))])


class MissingAwareCategoricalNB(CategoricalNB):
    """Categorical Naive Bayes that skips attributes coded 0 (missing / unseen level).

    In ``CategoricalNB`` a code never seen in training still receives the smoothed
    likelihood ``alpha / (N_y + alpha * K)``, whose ratio between the classes is about
    ``N_0 / N_1`` (~3.2 here): an unseen value would silently become evidence for the
    minority class. Skipping the attribute for that row is the standard Naive Bayes
    treatment of missing values (marginalisation). On rows without code 0 the model is
    identical to ``CategoricalNB``.
    """

    def _joint_log_likelihood(self, X):
        X = np.asarray(X)
        jll = np.zeros((X.shape[0], self.class_count_.shape[0]))
        for i in range(self.n_features_in_):
            idx = X[:, i]
            contrib = self.feature_log_prob_[i][:, idx].T
            contrib[idx == 0] = 0.0
            jll += contrib
        return jll + self.class_log_prior_


def original_feature_of(transformed_name: str, features=None) -> str:
    """Map a ColumnTransformer output name (e.g. 'cat__sex_Male') to its raw column."""
    body = transformed_name.split("__", 1)[-1]
    for col in sorted(features or ADULT_FEATURES, key=len, reverse=True):
        if body == col or body.startswith(col + "_"):
            return col
    return body


def pretty_feature_name(transformed_name: str, features=None) -> str:
    """'cat__relationship_Husband' -> 'relationship=Husband'; 'num__age' -> 'age'."""
    col = original_feature_of(transformed_name, features)
    body = transformed_name.split("__", 1)[-1]
    if body == col:
        return col
    level = body[len(col) + 1:]
    return f"{col}=" + ("(rare levels)" if level == "infrequent_sklearn" else level)


class ClassWeightedEstimator(ClassifierMixin, BaseEstimator):
    """Adds a ``class_weight`` option to classifiers that only accept ``sample_weight``.

    scikit-learn's ``GradientBoostingClassifier`` and ``AdaBoostClassifier`` have no
    ``class_weight`` parameter. With ``class_weight='balanced'`` every training row
    receives the weight ``n / (2 * n_class)``, which is exactly what
    ``class_weight='balanced'`` does for logistic regression and trees, so imbalance
    handling can be tuned in the same way for every model family.
    """

    def __init__(self, estimator=None, class_weight=None):
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X, y):
        from sklearn.base import clone
        from sklearn.utils.class_weight import compute_sample_weight
        sw = None if self.class_weight is None else compute_sample_weight(self.class_weight, y)
        self.estimator_ = clone(self.estimator).fit(X, y, sample_weight=sw)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def staged_predict_proba(self, X):
        return self.estimator_.staged_predict_proba(X)

    @property
    def feature_importances_(self):
        return self.estimator_.feature_importances_


def make_classifier(name: str, params: dict | None = None) -> Pipeline:
    """Leakage-safe pipeline for every classifier family used in Questions 2, 4 and 5.

    ``params`` uses pipeline keys (e.g. ``{'model__C': 0.1}``), exactly as stored in the
    frozen-hyperparameter files, so a tuned model can be rebuilt identically later.
    """
    from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                                  RandomForestClassifier)
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    builders = {
        "Logistic regression": lambda: (make_linear_preprocessor(), LogisticRegression(max_iter=5000)),
        "Categorical NB": lambda: (make_nb_categorical_preprocessor(10), MissingAwareCategoricalNB()),
        "Gaussian NB": lambda: (make_linear_preprocessor(), GaussianNB()),
        "k-NN": lambda: (make_linear_preprocessor(), KNeighborsClassifier(algorithm="brute")),
        "Decision tree": lambda: (make_tree_preprocessor(), DecisionTreeClassifier(random_state=SEED)),
        "Random forest": lambda: (make_tree_preprocessor(),
                                  RandomForestClassifier(random_state=SEED, n_jobs=1)),
        "AdaBoost": lambda: (make_tree_preprocessor(), ClassWeightedEstimator(
            AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                               random_state=SEED))),
        "Gradient boosting": lambda: (make_tree_preprocessor(), ClassWeightedEstimator(
            GradientBoostingClassifier(random_state=SEED))),
    }
    prep, model = builders[name]()
    pipe = Pipeline([("prep", prep), ("model", model)])
    if params:
        pipe.set_params(**params)
    return pipe


def param_label(v) -> str:
    """Text label of one hyperparameter value from cv_results_.

    pandas >= 3 stores a column such as [None, 'balanced'] with a string dtype in which None becomes NaN,
    so str(v) would give 'nan'; both None and NaN are therefore mapped to 'None'.
    """
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "None"
    return str(v)


def describe_params(params: dict) -> str:
    """Compact human-readable hyperparameter string from pipeline keys."""
    out = []
    for k, v in params.items():
        key = k.split("__")[-1]
        if k.startswith("model__estimator__estimator__"):
            key = "base_" + key
        if isinstance(v, float):
            v = f"{v:.4g}"
        out.append(f"{key}={v}")
    return ", ".join(out)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def clf_metrics(y_true, y_pred, y_score=None) -> dict:
    """Accuracy, balanced accuracy, macro-F1, per-class P/R/F1 and (if scores) ROC/PR-AUC."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {"accuracy": accuracy_score(y_true, y_pred),
           "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
           "precision_neg": p[0], "recall_neg": r[0], "f1_neg": f[0],
           "precision_pos": p[1], "recall_pos": r[1], "f1_pos": f[1],
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    if y_score is not None:
        out["roc_auc"] = roc_auc_score(y_true, y_score)
        out["pr_auc"] = average_precision_score(y_true, y_score)
    return out


def macro_f1_from_counts(tp, fp, fn, tn):
    """Vectorised binary macro-F1 from confusion counts (used by the bootstrap)."""
    tp, fp, fn, tn = (np.asarray(a, dtype=float) for a in (tp, fp, fn, tn))
    with np.errstate(divide="ignore", invalid="ignore"):
        f_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
    return (f_pos + f_neg) / 2


CLASSIFICATION_SCORING = {"f1_macro": "f1_macro", "accuracy": "accuracy",
                          "balanced_accuracy": "balanced_accuracy", "roc_auc": "roc_auc",
                          "average_precision": "average_precision"}


def paired_bootstrap_macro_f1(y_true, pred_a, pred_b, n_boot: int = 10_000,
                              seed: int = SEED, chunk: int = 500):
    """Paired bootstrap of the macro-F1 difference A - B.

    Sampling unit: one evaluation example (row). Each resample draws ``n`` rows with
    replacement and scores *both* models on the *same* rows, so the correlation
    between the two models' errors is preserved. Returns the observed difference,
    the bootstrap distribution of differences and both models' resampled scores.
    """
    y_true, pred_a, pred_b = (np.asarray(a).astype(int) for a in (y_true, pred_a, pred_b))
    n = len(y_true)
    # cell code 0=TN, 1=FP, 2=FN, 3=TP for each model
    code_a, code_b = 2 * y_true + pred_a, 2 * y_true + pred_b
    onehot_a = np.eye(4)[code_a]
    onehot_b = np.eye(4)[code_b]
    rng = np.random.default_rng(seed)
    fa, fb = [], []
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=m)  # resampling counts per row
        ca, cb = w @ onehot_a, w @ onehot_b
        fa.append(macro_f1_from_counts(ca[:, 3], ca[:, 1], ca[:, 2], ca[:, 0]))
        fb.append(macro_f1_from_counts(cb[:, 3], cb[:, 1], cb[:, 2], cb[:, 0]))
    fa, fb = np.concatenate(fa), np.concatenate(fb)
    obs = f1_score(y_true, pred_a, average="macro") - f1_score(y_true, pred_b, average="macro")
    return {"observed": obs, "diff": fa - fb, "score_a": fa, "score_b": fb}


def inject_mcar(X: pd.DataFrame, rate: float, seed: int, columns=None) -> pd.DataFrame:
    """Missing-completely-at-random corruption: each cell of ``columns`` is blanked
    independently with probability ``rate`` (deterministic given ``seed``)."""
    columns = list(columns or X.columns)
    rng = np.random.default_rng(seed)
    mask = rng.random((len(X), len(columns))) < rate
    Xc = X.copy()
    for j, c in enumerate(columns):
        Xc.loc[mask[:, j], c] = np.nan
    return Xc


def time_fit_predict(model, X_fit, y_fit, X_pred, n_fit: int = 1, n_pred: int = 5):
    """Median wall-clock fit time (s) and inference time (ms per 1,000 rows)."""
    from sklearn.base import clone
    fit_times, fitted = [], None
    for _ in range(n_fit):
        m = clone(model)
        with Timer() as t:
            m.fit(X_fit, y_fit)
        fit_times.append(t.s)
        fitted = m
    pred_times = []
    for _ in range(n_pred):
        with Timer() as t:
            fitted.predict_proba(X_pred)
        pred_times.append(t.s)
    return fitted, float(np.median(fit_times)), float(1000 * np.median(pred_times) / len(X_pred) * 1000)


# ----------------------------------------------------------------------------
# Regression dataset: Ames Housing (De Cock, 2011, Journal of Statistics Education)
# ----------------------------------------------------------------------------
AMES_URL = "https://jse.amstat.org/v19n3/decock/AmesHousing.txt"
AMES_DOC_URL = "https://jse.amstat.org/v19n3/decock/DataDocumentation.txt"
AMES_FILE = DATA_RAW / "AmesHousing.txt"
AMES_DOC_FILE = DATA_RAW / "AmesHousing_DataDocumentation.txt"
AMES_QUALITY_COLS = ["ExterQual", "ExterCond", "BsmtQual", "BsmtCond", "HeatingQC",
                     "KitchenQual", "FireplaceQu", "GarageQual", "GarageCond", "PoolQC"]
AMES_QUALITY_MAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1, "NA": 0}
# Numeric-looking codes that are nominal (dwelling class, month and year of sale).
AMES_NOMINAL_NUMERIC = ["MSSubClass", "MoSold", "YrSold"]


def _download(url: str, path: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (course project)"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        path.write_bytes(resp.read())


def load_ames_raw(naive_na: bool = False) -> pd.DataFrame:
    """Raw Ames table (2,930 sales, 82 columns).

    ``naive_na=False`` (default, correct): only empty cells are missing, so the
    documented category strings 'NA' (e.g. "no alley access") and 'None' (no masonry
    veneer) are kept as legitimate categories. ``naive_na=True`` reproduces pandas'
    default parsing, which silently turns those categories into missing values.
    """
    if not AMES_FILE.exists():
        _download(AMES_URL, AMES_FILE)
    if not AMES_DOC_FILE.exists():
        try:
            _download(AMES_DOC_URL, AMES_DOC_FILE)
        except Exception:  # documentation is optional for the analysis
            pass
    if naive_na:
        return pd.read_csv(AMES_FILE, sep="\t")
    return pd.read_csv(AMES_FILE, sep="\t", keep_default_na=False, na_values=[""])


def ames_clean_names(df: pd.DataFrame) -> pd.DataFrame:
    return df.rename(columns=lambda c: re.sub(r"[ /]", "", c))


def collect_environment() -> dict:
    """Compact hardware/software summary for the reproducibility appendix."""
    import importlib
    info = {"os": f"{platform.system()} {platform.release()} ({platform.version()})",
            "machine": platform.machine(), "python": sys.version.split()[0],
            "logical_cpus": os.cpu_count(), "n_jobs_used": N_JOBS}
    cpu = platform.processor()
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
            info["ram_gb"] = round(stat.ullTotalPhys / 1024 ** 3, 1)
        except Exception:
            pass
    else:
        try:
            info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3, 1)
        except (ValueError, OSError, AttributeError):
            pass
    info["cpu"] = cpu
    for pkg in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "joblib"]:
        try:
            info[pkg] = importlib.import_module(pkg).__version__
        except Exception:
            info[pkg] = "n/a"
    return info
