"""Build Figure 1 (pure-vector REALM overview schematic) from assets/fig1.tex."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
TEX_SRC = ASSETS_DIR / "fig1.tex"
BASE_PDF = ASSETS_DIR / "fig1_base.pdf"
FIG_DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"


def main() -> None:
    if not TEX_SRC.exists() or not BASE_PDF.exists():
        raise FileNotFoundError(f"Missing Figure 1 vector assets in {ASSETS_DIR}")

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_pdf = FIG_DIR / "fig1.pdf"
    out_png = FIG_DIR / "fig1.png"

    with tempfile.TemporaryDirectory(prefix="realm_fig1_") as tmpdir:
        tmp = Path(tmpdir)
        shutil.copy2(TEX_SRC, tmp / "fig1.tex")
        shutil.copy2(BASE_PDF, tmp / "fig1_base.pdf")

        res = subprocess.run(
            ["xelatex", "-interaction=nonstopmode", "-halt-on-error", "fig1.tex"],
            cwd=tmp,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"xelatex failed for fig1.tex:\n{res.stdout}\n{res.stderr}")

        built_pdf = tmp / "fig1.pdf"
        shutil.copy2(built_pdf, out_pdf)

        if shutil.which("pdftoppm"):
            subprocess.run(
                ["pdftoppm", "-png", "-r", "300", "-singlefile", str(out_pdf), str(out_png.with_suffix(""))],
                check=True,
            )

    print(f"Saved pure-vector Figure 1 to {out_pdf} and {out_png}")


if __name__ == "__main__":
    main()
