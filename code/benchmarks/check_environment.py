#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import json
import platform
import shutil
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

REQUIRED_PACKAGES = [
    ("numpy", "1.26.4"),
    ("scipy", "1.15.3"),
    ("pandas", "2.2.0"),
    ("sklearn", "1.7.0"),
    ("anndata", "0.11.4"),
    ("scanpy", "1.11.3"),
    ("igraph", "0.11.9"),
    ("leidenalg", "0.10.2"),
    ("umap", "0.5.9.post2"),
    ("numba", "0.59.1"),
    ("matplotlib", "3.8.0"),
    ("yaml", "6.0.1"),
    ("thisplot", "0.2.5"),
]


def _pkg_version(mod_name: str) -> str:
    mod = importlib.import_module(mod_name)
    if mod_name == "leidenalg":
        return version("leidenalg")
    return str(getattr(mod, "__version__", "installed"))


def feature_mask(data, column="highly_variable"):
    mask = data.var[column]
    if mask.isna().any() or not mask.isin([False, True]).all():
        raise ValueError(f"{column} must contain only booleans or 0 and 1")
    return mask.to_numpy(dtype=bool)


def require_frozen_realm():
    import realm

    defaults_path = (
        Path(__file__).resolve().parents[2] / "results/g5_validation/defaults.json"
    )
    if defaults_path.is_file():
        if asdict(realm.REALMConfig()) != json.loads(defaults_path.read_text()):
            raise RuntimeError("REALM defaults differ from the benchmark configuration")
    return str(getattr(realm, "__version__", "installed"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Preflight check for REALM manuscript pipelines."
    )
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--require-clean-out", action="store_true")
    parser.add_argument("--require-inputs", nargs="*", default=[])
    parser.add_argument("--require-realm", action="store_true")
    args = parser.parse_args()

    print(
        f"Python: {sys.version.split()[0]} ({platform.system()} {platform.machine()})"
    )
    missing = []
    different = []
    for mod_name, ref_ver in REQUIRED_PACKAGES:
        try:
            ver = _pkg_version(mod_name)
            if mod_name not in ("matplotlib", "yaml") and ver != ref_ver:
                different.append(mod_name)
            print(f"  {mod_name:14s} {ver} (reference: {ref_ver})")
        except ImportError:
            missing.append(mod_name)
            print(f"  {mod_name:14s} MISSING (reference: {ref_ver})")

    if args.require_realm:
        try:
            ver = _pkg_version("realm")
            require_frozen_realm()
            print(f"  {'realm':14s} {ver}")
        except ImportError:
            missing.append("realm")
            print(f"  {'realm':14s} MISSING (install py-realm)")

    compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    print(f"  C++ compiler  : {compiler or 'NOT FOUND'}")
    print(
        f"  Rscript       : {shutil.which('Rscript') or 'not found (optional for Python-only path)'}"
    )

    if args.data_root is not None:
        print(f"  DATA_ROOT     : {args.data_root}")
    if args.out_root is not None:
        print(f"  OUT_ROOT      : {args.out_root}")
        if (
            args.require_clean_out
            and args.out_root.exists()
            and any(args.out_root.iterdir())
        ):
            raise SystemExit(
                f"Output directory is not empty: {args.out_root}. "
                "Specify a fresh directory to avoid mixing runs."
            )

    missing_inputs = [str(Path(p)) for p in args.require_inputs if not Path(p).exists()]
    if missing_inputs:
        raise SystemExit(f"Missing required input paths: {', '.join(missing_inputs)}")

    if missing:
        raise SystemExit(
            f"Missing required Python packages: {', '.join(missing)}. "
            "Install dependencies with: pip install -r code/requirements/requirements.txt"
        )
    if different:
        print(f"Dependency versions differ from the reference: {', '.join(different)}")
        print("Use code/requirements/requirements.txt for a matched replay.")
    else:
        print("Preflight check PASSED.")


if __name__ == "__main__":
    main()
