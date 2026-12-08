"""Convert a percent-format Python script (``# %%`` cells) into a Jupyter notebook.

Usage:  python tools/py2nb.py scripts/q1_data_preparation_leakage.py notebooks/Q1.ipynb

Cell markers:
    # %%               -> code cell
    # %% [markdown]    -> markdown cell (leading '# ' is stripped from each line)
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat


def convert(src: Path, dst: Path) -> nbformat.NotebookNode:
    lines = Path(src).read_text(encoding="utf-8").splitlines()
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if not text.strip():
            return
        if kind == "markdown":
            md = []
            for ln in text.splitlines():
                if ln.startswith("# "):
                    md.append(ln[2:])
                elif ln.startswith("#"):
                    md.append(ln[1:])
                else:
                    md.append(ln)
            cells.append(nbformat.v4.new_markdown_cell("\n".join(md)))
        else:
            cells.append(nbformat.v4.new_code_cell(text))

    for ln in lines:
        if ln.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in ln else "code"
            buf = []
        else:
            buf.append(ln)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, dst)
    return nb


if __name__ == "__main__":
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
    print("wrote", sys.argv[2])
