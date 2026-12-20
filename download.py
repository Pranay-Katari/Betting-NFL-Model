import subprocess, sys, zipfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

base = "https://www.kaggle.com/api/v1/datasets/download/ameau01/nfl-big-data-bowl-2025-archived-data/"
root = Path("data/raw")
root.mkdir(parents=True, exist_ok=True)


def get(name):
    p = root / (name + ".csv")
    if p.exists():
        return
    tmp = p.with_suffix(".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "2", base + p.name, "-o", str(tmp)], check=True
    )
    if zipfile.is_zipfile(tmp):
        with zipfile.ZipFile(tmp) as z, z.open(p.name) as src, p.with_suffix(
            ".tmp"
        ).open("wb") as out:
            shutil.copyfileobj(src, out)
        tmp.unlink()
        tmp = p.with_suffix(".tmp")
    if b"Id" not in tmp.open("rb").read(500):
        raise ValueError(name)
    tmp.rename(p)
    print(p, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(
            pool.map(
                get,
                ["games", "plays", "players", "player_play"]
                + ["tracking_week_" + str(i) for i in range(1, int(sys.argv[1]) + 1)],
            )
        )
