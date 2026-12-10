"""Command line:  eegpipe config | scan | validate | run

  eegpipe config  --out project.yaml                       write the default config to edit
  eegpipe scan    --files files.csv --config project.yaml --out scan.csv    header-level file QC
  eegpipe validate --config project.yaml --out validation.csv              known-answer checks
  eegpipe run     --files files.csv --config project.yaml --out results/ [--figures] [--no-connectivity]

files.csv has columns id, path and any metadata columns (group, condition ...).
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import DEFAULT_CONFIG, load_config, save_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="eegpipe")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config"); c.add_argument("--out", required=True)
    s = sub.add_parser("scan"); s.add_argument("--files", required=True); s.add_argument("--config"); s.add_argument("--out", required=True)
    v = sub.add_parser("validate"); v.add_argument("--config"); v.add_argument("--out", required=True)
    r = sub.add_parser("run"); r.add_argument("--files", required=True); r.add_argument("--config"); r.add_argument("--out", required=True)
    r.add_argument("--figures", action="store_true"); r.add_argument("--no-connectivity", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "config":
        print("config sha256:", save_config(DEFAULT_CONFIG, a.out))
        return 0
    cfg = load_config(a.config)
    if a.cmd == "scan":
        from .io import file_qc
        files = pd.read_csv(a.files)
        rows = [dict(id=r["id"], **file_qc(r["path"], cfg)) for _, r in files.iterrows()]
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"{len(rows)} files scanned -> {a.out}")
        return 0
    if a.cmd == "validate":
        from .validation import run_all
        t = run_all(cfg)
        t.to_csv(a.out, index=False)
        print(t.to_string(index=False))
        return 0 if t.passed.all() else 1
    if a.cmd == "run":
        from .pipeline import run_dataset
        qc = run_dataset(pd.read_csv(a.files), a.out, cfg, figures=a.figures, connectivity=not a.no_connectivity)
        print(qc.status.value_counts().to_string())
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
