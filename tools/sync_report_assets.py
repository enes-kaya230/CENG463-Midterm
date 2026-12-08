"""Copy the generated LaTeX tables/macros and PDF figures into report/generated/.

The report then compiles from the report/ folder alone (locally or after uploading the
folder to Overleaf), while results/ remains the canonical output of the notebooks.

Usage:  python tools/sync_report_assets.py
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_TAB, SRC_FIG = ROOT / "results" / "tables", ROOT / "results" / "figures"
DST = ROOT / "report" / "generated"


def main() -> None:
    for sub in ("tables", "figures"):
        d = DST / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    n_tab = n_fig = 0
    for f in sorted(SRC_TAB.glob("*.tex")):
        shutil.copy2(f, DST / "tables" / f.name)
        n_tab += 1
    for f in sorted(SRC_FIG.glob("*.pdf")):
        shutil.copy2(f, DST / "figures" / f.name)
        n_fig += 1
    print(f"copied {n_tab} LaTeX tables and {n_fig} PDF figures to {DST}")


if __name__ == "__main__":
    main()
