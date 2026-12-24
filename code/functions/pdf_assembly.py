import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


TEX_BINS = [
    "/Library/TeX/texbin",
    str(Path.home() / ".local" / "TinyTeX" / "bin" / "x86_64-linux"),
    "/opt/homebrew/bin",
    "/usr/local/bin",
]


@dataclass(frozen=True)
class PdfPanel:
    panel_id: str
    x: float
    y: float
    width: float
    source: Path
    label_x: Optional[float] = None
    label_y: Optional[float] = None
    crop: bool = False


def _tool_env(work_dir: Path) -> Dict[str, str]:
    env = dict(os.environ)
    existing = [p for p in TEX_BINS if Path(p).is_dir()]
    env["PATH"] = os.pathsep.join(existing + [env.get("PATH", "")])
    env["TMPDIR"] = str(work_dir)
    return env


def _find_tool(name: str, env: Dict[str, str]) -> str:
    found = shutil.which(name, path=env["PATH"])
    if not found:
        raise RuntimeError(f"Required tool not found on PATH: {name}")
    return found


def crop_pdf_tight(pdf_path: Path, margins: str = "1 1 1 1") -> Path:
    with tempfile.TemporaryDirectory(prefix="realm_crop_") as td:
        work = Path(td)
        env = _tool_env(work)
        pdfcrop = _find_tool("pdfcrop", env)
        out_tmp = work / pdf_path.name
        subprocess.run(
            [pdfcrop, "--margins", margins, str(pdf_path), str(out_tmp)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        shutil.copy2(out_tmp, pdf_path)
    return pdf_path


def measure_aspect(pdf_path: Path) -> float:
    env = _tool_env(pdf_path.parent)
    pdfinfo = _find_tool("pdfinfo", env)
    res = subprocess.run(
        [pdfinfo, str(pdf_path)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    for line in res.stdout.splitlines():
        if line.startswith("Page size:"):
            nums = [float(x) for x in re.findall(r"[0-9]+(?:\.[0-9]+)?", line)]
            if len(nums) >= 2:
                return nums[1] / nums[0]
    raise RuntimeError(f"Unable to parse page size from pdfinfo for {pdf_path}")


def layout_equal_height_row(
    panel_paths: Sequence[Path],
    x_left: float = 6.0,
    x_right: float = 180.0,
    gap_col: float = 5.5,
) -> Tuple[float, List[Tuple[float, float]]]:
    n = len(panel_paths)
    usable_w = (x_right - x_left) - gap_col * (n - 1)
    aspects = [measure_aspect(p) for p in panel_paths]
    inv_sum = sum(1.0 / a for a in aspects)
    h_row = usable_w / inv_sum
    widths = [h_row / a for a in aspects]
    coords: List[Tuple[float, float]] = []
    cur_x = x_left
    for w in widths:
        coords.append((cur_x, w))
        cur_x += w + gap_col
    return h_row, coords


def assemble_pdf_figure(
    stem: str,
    page: Tuple[float, float],
    panels: Sequence[PdfPanel],
    out_dir: Path,
    png_dpi: int = 300,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="realm_composite_") as td:
        work = Path(td)
        cropped_dir = work / "cropped"
        cropped_dir.mkdir(parents=True, exist_ok=True)
        env = _tool_env(work)
        pdfcrop = _find_tool("pdfcrop", env)
        xelatex = _find_tool("xelatex", env)
        pdftoppm = _find_tool("pdftoppm", env)

        panel_files: Dict[str, Path] = {}
        for p in panels:
            dst = cropped_dir / f"{stem}_{p.panel_id}.pdf"
            if p.crop:
                subprocess.run(
                    [pdfcrop, "--margins", "3 3 3 3", str(p.source), str(dst)],
                    check=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
            else:
                shutil.copy2(p.source, dst)
            panel_files[p.panel_id] = dst

        page_w, page_h = page
        node_lines: List[str] = []
        for p in panels:
            lx = p.x - 3.6 if p.label_x is None else p.label_x
            ly = p.y if p.label_y is None else p.label_y
            src_posix = panel_files[p.panel_id].resolve().as_posix()
            node_lines.append(
                f"  \\node[anchor=north west,inner sep=0pt] at ({p.x:.3f},{p.y:.3f}) "
                f"{{\\includegraphics[width={p.width:.3f}mm]{{\\detokenize{{{src_posix}}}}}}};"
            )
            node_lines.append(f"  \\panellabel{{{lx:.3f}}}{{{ly:.3f}}}{{{p.panel_id}}}")

        tex_lines = [
            "\\documentclass{article}",
            f"\\usepackage[paperwidth={page_w:.3f}mm,paperheight={page_h:.3f}mm,margin=0mm]{{geometry}}",
            "\\usepackage{fontspec}",
            "\\setsansfont{Arial}",
            "\\usepackage{graphicx}",
            "\\usepackage{tikz}",
            "\\pagestyle{empty}",
            "\\setlength{\\parindent}{0pt}",
            "\\newcommand{\\panellabel}[3]{%",
            "  \\node[anchor=north west,inner sep=0pt,font=\\sffamily\\bfseries\\fontsize{10}{10}\\selectfont] at (#1,#2) {#3};%",
            "}",
            "\\begin{document}",
            "\\noindent",
            "\\begin{tikzpicture}[x=1mm,y=1mm]",
            f"  \\useasboundingbox (0,0) rectangle ({page_w:.3f},{page_h:.3f});",
            *node_lines,
            "\\end{tikzpicture}",
            "\\end{document}",
        ]
        tex_path = work / f"{stem}.tex"
        tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

        subprocess.run(
            [xelatex, "-halt-on-error", "-interaction=nonstopmode", f"-output-directory={work}", str(tex_path)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )

        compiled_pdf = work / f"{stem}.pdf"
        out_pdf = out_dir / f"{stem}.pdf"
        subprocess.run(
            [pdfcrop, "--margins", "6 6 6 6", str(compiled_pdf), str(out_pdf)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        out_png_prefix = out_dir / stem
        subprocess.run(
            [pdftoppm, "-png", "-r", str(png_dpi), "-singlefile", str(out_pdf), str(out_png_prefix)],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
    return out_pdf
