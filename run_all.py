"""Reproduce every result of the study.

    python run_all.py              # convert scripts -> notebooks and execute Q1..Q5 in order
    python run_all.py --only q3    # execute a single question
    python run_all.py --scripts    # run the plain .py scripts instead of notebooks

The order matters: Q1 writes the fixed split, Q2/Q4 write the frozen hyperparameters
that Q5 loads, and only Q5(e) opens the sealed test partition.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# CENG463_SMOKE=1 runs everything on small subsamples (code test only) into separate folders.
SMOKE = os.environ.get("CENG463_SMOKE") == "1"
RESULTS = ROOT / ("results_smoke" if SMOKE else "results")
NB_DIR = ROOT / ("notebooks_smoke" if SMOKE else "notebooks")
STEPS = [
    ("q1", "q1_data_preparation_leakage"),
    ("q2", "q2_classification_error_analysis"),
    ("q3", "q3_regression_regularization"),
    ("q4", "q4_trees_bagging_boosting"),
    ("q5", "q5_robustness_model_selection"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=[s for s, _ in STEPS])
    ap.add_argument("--scripts", action="store_true", help="run .py scripts (no notebooks)")
    args = ap.parse_args()

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("MPLBACKEND", "Agg")
    env["PYTHONIOENCODING"] = "utf-8"  # Windows consoles may default to a legacy code page
    env["PYTHONUTF8"] = "1"
    os.environ.update({k: env[k] for k in ("PYTHONPATH", "PYTHONIOENCODING", "PYTHONUTF8")})

    sys.path.insert(0, str(ROOT / "tools"))
    from py2nb import convert  # noqa: E402
    from sync_report_assets import main as sync_report  # noqa: E402

    runtimes_file = RESULTS / "logs" / "runtimes.json"
    runtimes = json.loads(runtimes_file.read_text()) if runtimes_file.exists() else {}
    for key, stem in STEPS:
        if args.only and key != args.only:
            continue
        script = ROOT / "scripts" / f"{stem}.py"
        t0 = time.time()
        if args.scripts:
            print(f"[{key}] python {script.name}", flush=True)
            subprocess.run([sys.executable, str(script)], cwd=ROOT, env=env, check=True)
        else:
            import nbformat
            from nbclient import NotebookClient
            nb_path = NB_DIR / f"{stem}.ipynb"
            nb = convert(script, nb_path)
            print(f"[{key}] executing {nb_path.name}", flush=True)
            client = NotebookClient(nb, timeout=None, kernel_name="python3",
                                    resources={"metadata": {"path": str(NB_DIR)}})
            try:
                client.execute()
            finally:
                nbformat.write(nb, nb_path)
        runtimes[key] = round(time.time() - t0, 1)
        print(f"[{key}] done in {runtimes[key]:.1f} s", flush=True)
        runtimes_file.parent.mkdir(parents=True, exist_ok=True)
        runtimes_file.write_text(json.dumps(runtimes, indent=2))
    write_environment_table(runtimes)
    if not SMOKE:
        sync_report()


def write_environment_table(runtimes: dict) -> None:
    """Compact hardware/software summary (LaTeX + JSON) for the report appendix."""
    sys.path.insert(0, str(ROOT / "src"))
    import ceng463_common as C  # noqa: E402
    import pandas as pd  # noqa: E402
    env = C.collect_environment()
    labels = {"q1": "Q1 notebook", "q2": "Q2 notebook", "q3": "Q3 notebook", "q4": "Q4 notebook",
              "q5": "Q5 notebook"}
    rows = [("Operating system", env["os"]), ("CPU", f"{env['cpu']} ({env['logical_cpus']} logical cores)"),
            ("Memory", f"{env.get('ram_gb', 'n/a')} GB"), ("Parallel workers (n_jobs)", str(env["n_jobs_used"])),
            ("Python", env["python"])]
    rows += [(pkg, env[pkg]) for pkg in ["numpy", "pandas", "scipy", "sklearn", "matplotlib", "joblib"]]
    rows += [(f"Run time: {labels[k]}", f"{v / 60:.1f} min") for k, v in sorted(runtimes.items())]
    C.save_table(pd.DataFrame(rows, columns=["item", "value"]).replace({"sklearn": "scikit-learn"}),
                 "environment", col_format="lp{10cm}")
    # Data checksums: lets a reader verify that a re-download produced byte-identical data.
    import hashlib  # noqa: E402
    data_rows = []
    for f in [ROOT / "data" / "raw" / "adult_openml1590.csv", ROOT / "data" / "raw" / "AmesHousing.txt",
              ROOT / "data" / "splits" / "adult_split_seed463.csv"]:
        if f.exists():
            data_rows.append((f.relative_to(ROOT).as_posix(), f"{f.stat().st_size / 1e6:.2f} MB",
                              hashlib.sha256(f.read_bytes()).hexdigest()[:16]))
    C.save_table(pd.DataFrame(data_rows, columns=["file", "size", "SHA-256 (first 16 hex digits)"]),
                 "data_checksums", col_format="lrl")
    C.save_json({**env, "runtimes_s": runtimes, "data_sha256_16": {r[0]: r[2] for r in data_rows}},
                C.RESULTS / "logs" / "environment.json")


if __name__ == "__main__":
    main()
