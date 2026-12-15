#!/usr/bin/env python3
"""Build the Kaggle copies of the notebooks and push them with the Kaggle CLI.

The GitHub notebooks read data from local folders or download it. Kaggle mounts
data sources read-only under /kaggle/input, so each Kaggle copy gets a small
patch to its data-loading cell (and a header cell that links back here). No
other code changes. Patches are exact string replacements that must match once,
so a changed notebook fails loudly instead of silently pushing an unpatched copy.

Usage:
    python kaggle/push.py                  # build and push all three
    python kaggle/push.py credit-default   # one project
    python kaggle/push.py --build-only     # write kaggle/build/ without pushing
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "kaggle" / "build"
REPO_URL = "https://github.com/dpologdvinity/applied-ml-projects"

HEADER = (
    "**Kaggle copy** of [`dpologdvinity/applied-ml-projects/{folder}`]({repo}/tree/master/{folder}), "
    "coursework for Columbia's Applied Machine Learning course (COMS 4995, Fall 2026). "
    "The submitted report (PDF) is [here]({repo}/blob/master/{folder}/report/{report}).\n\n"
    "I chose the dataset and the modelling choices from options Claude Code laid out and answered "
    "the guided interpretation questions; Claude Code wrote the notebook code and drafted the "
    "report, and the report's AI Tool Usage Disclosure section states the split exactly.\n\n"
    "{data_note}"
)

PROJECTS: dict[str, dict] = {
    "heart-disease": {
        "notebook": "uci-heart-disease.ipynb",
        "report": "heart-disease-report.pdf",
        "data_note": (
            "**Data on Kaggle.** The code downloads the four hospital files straight from the UCI "
            "repository (internet is enabled). The attached dataset is the same 920-row table, kept "
            "as a reference copy."
        ),
        "patches": [],
    },
    "credit-default": {
        "notebook": "hw2_home_credit.ipynb",
        "report": "credit-default-report.pdf",
        "data_note": (
            "**Data on Kaggle.** `application_train.csv` is read from the attached Home Credit "
            "Default Risk competition data at `/kaggle/input/home-credit-default-risk/`; the "
            "download cell is skipped."
        ),
        "patches": [
            (
                "if not (os.path.exists('data/application_train.csv') or "
                "os.path.exists('data/application_train.csv.zip')):",
                "if not (os.path.exists('/kaggle/input/home-credit-default-risk/application_train.csv')\n"
                "        or os.path.exists('data/application_train.csv') or "
                "os.path.exists('data/application_train.csv.zip')):",
            ),
            (
                "path = 'data/application_train.csv'\n",
                "KAGGLE_PATH = '/kaggle/input/home-credit-default-risk/application_train.csv'  "
                "# Kaggle copy: competition data is mounted read-only\n"
                "path = KAGGLE_PATH if os.path.exists(KAGGLE_PATH) else 'data/application_train.csv'\n",
            ),
        ],
    },
    "tiny-shakespeare-transformer": {
        "notebook": "hw3_tiny_shakespeare_transformer.ipynb",
        "report": "tiny-shakespeare-transformer-report.pdf",
        "data_note": (
            "**Data on Kaggle.** `input.txt` is copied from the attached Tiny Shakespeare dataset "
            "(same SHA-256 as the 2026-12-01 download the notebook checks for); the download is "
            "skipped. Run with a GPU accelerator."
        ),
        "patches": [
            (
                "if not os.path.exists(DATA_PATH):\n    urllib.request.urlretrieve(DATA_URL, DATA_PATH)\n",
                "KAGGLE_COPY = \"/kaggle/input/tiny-shakespeare-karpathys-repo/tiny_shakespeare.txt\"  "
                "# Kaggle copy: attached dataset\n"
                "if not os.path.exists(DATA_PATH) and os.path.exists(KAGGLE_COPY):\n"
                "    import shutil\n"
                "    shutil.copyfile(KAGGLE_COPY, DATA_PATH)\n"
                "if not os.path.exists(DATA_PATH):\n    urllib.request.urlretrieve(DATA_URL, DATA_PATH)\n",
            ),
        ],
    },
}


def patch_notebook(project: str, spec: dict) -> dict:
    """Return the notebook JSON with the header cell and data-path patches applied."""
    nb = json.loads((ROOT / project / spec["notebook"]).read_text(encoding="utf-8"))
    for old, new in spec["patches"]:
        hits = [c for c in nb["cells"] if c["cell_type"] == "code" and old in "".join(c["source"])]
        occurrences = sum("".join(c["source"]).count(old) for c in hits)
        if len(hits) != 1 or occurrences != 1:
            raise SystemExit(
                f"{project}: patch matched {occurrences} time(s) in {len(hits)} cell(s), expected 1:\n{old}"
            )
        cell = hits[0]
        cell["source"] = "".join(cell["source"]).replace(old, new, 1).splitlines(keepends=True)
    header = HEADER.format(
        folder=project, repo=REPO_URL, report=spec["report"], data_note=spec["data_note"]
    )
    nb["cells"].insert(0, {"cell_type": "markdown", "id": "kaggle-header", "metadata": {}, "source": header.splitlines(keepends=True)})
    return nb


def build(project: str) -> Path:
    spec = PROJECTS[project]
    out = BUILD / project
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / spec["notebook"]).write_text(
        json.dumps(patch_notebook(project, spec), indent=1, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    shutil.copyfile(ROOT / "kaggle" / project / "kernel-metadata.json", out / "kernel-metadata.json")
    return out


def main(argv: list[str]) -> None:
    build_only = "--build-only" in argv
    names = [a for a in argv if not a.startswith("--")] or list(PROJECTS)
    unknown = [n for n in names if n not in PROJECTS]
    if unknown:
        raise SystemExit(f"unknown project(s) {unknown}; choose from {list(PROJECTS)}")
    for name in names:
        folder = build(name)
        print(f"built {folder.relative_to(ROOT)}")
        if not build_only:
            subprocess.run(["kaggle", "kernels", "push", "-p", str(folder)], check=True)


if __name__ == "__main__":
    main(sys.argv[1:])
