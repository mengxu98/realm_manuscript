from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tarfile
import shutil
from time import sleep

url = "https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Human_Colon_Cancer/Visium_HD_Human_Colon_Cancer_binned_outputs.tar.gz"
d = Path(__file__).resolve().parent / "crc"
chunks = d / "chunks"
chunks.mkdir(parents=True, exist_ok=True)
size = 15886623172
block = 32 * 1024**2


def fetch(i):
    end = min(size, i + block) - 1
    file = chunks / f"{i:012d}"
    if file.exists() and file.stat().st_size == end - i + 1:
        return file
    tmp = file.with_suffix(".part")
    for k in range(5):
        ret = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "180",
                "--connect-timeout",
                "12",
                "-r",
                f"{i}-{end}",
                url,
                "-o",
                tmp,
                "-D",
                "-",
            ],
            capture_output=True,
        )
        if (
            not ret.returncode
            and f"content-range: bytes {i}-{end}/{size}" in ret.stdout.lower().decode()
            and tmp.stat().st_size == end - i + 1
        ):
            tmp.replace(file)
            print(file.name, flush=True)
            return file
        sleep(2**k)
    raise RuntimeError((i, ret.stderr))


archive = d / "binned_outputs.tar.gz"
if not archive.exists():
    with ThreadPoolExecutor(8) as pool:
        files = list(pool.map(fetch, range(0, size, block)))
    with archive.with_suffix(".part").open("wb") as sink:
        for f in files:
            with f.open("rb") as source:
                shutil.copyfileobj(source, sink)
    archive.with_suffix(".part").replace(archive)
assert archive.stat().st_size == size
subprocess.run(["gzip", "-t", archive], check=True)
if not (d / "annotation.csv").exists():
    subprocess.run(
        [
            "curl",
            "-fLsS",
            "--max-time",
            "180",
            "https://zenodo.org/records/11077886/files/16um_squares_annotation.csv?download=1",
            "-o",
            d / "annotation.csv",
        ],
        check=True,
    )
with tarfile.open(archive, "r|gz") as tar:
    for f in tar:
        if f.name == "binned_outputs/square_016um/filtered_feature_bc_matrix.h5":
            with (d / "matrix.h5").open("wb") as sink:
                shutil.copyfileobj(tar.extractfile(f), sink)
            break
    else:
        raise RuntimeError("missing matrix")
