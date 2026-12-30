"""Compare the best validation epoch of fold-zero experiments against the saved baseline."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from optimize import base, evaluate, times


def compare():
    root = Path("reports/experiments")
    with np.load("reports/nfl/full-17-0/predictions.npz") as ref:
        chunks = [
            dict(np.load(f)) for f in sorted(Path("data/processed").glob("*.npz"))
        ]
        base.d = {
            k: np.concatenate([a[k] for a in chunks])
            for k in ["game", "play", "mask", "yards", "complete"]
        }
        for key in ["game", "play", "mask"]:
            if not np.array_equal(base.d[key], ref[key]):
                raise ValueError("Baseline and cache mismatch")
        base.Y, base.C = base.d["yards"], base.d["complete"]
        games = json.loads(Path("reports/nfl/full-17-0/run.json").read_text())[
            "splits"
        ][2]
        ids = np.flatnonzero(np.isin(base.d["game"], games))
        rows = [
            dict(name="original", frame=t, **evaluate(ids, ref["pred"][ids, t], t))
            for t in times
        ]
    for path in root.glob("*/history.csv"):
        folder = path.parent
        args = json.loads((folder / "config.json").read_text())["args"]
        if args["demo"] or args["test"] or args["fold"] != 0:
            continue
        if not np.array_equal(np.load(folder / "split.npz")["validation"], ids):
            raise ValueError("Split mismatch")
        h = pd.read_csv(path)
        best = h.loc[h.objective.idxmin()]
        for t in times:
            rows.append(
                dict(
                    name=folder.name,
                    frame=t,
                    epoch=int(best.epoch),
                    **{
                        k.rsplit("_", 1)[0]: v
                        for k, v in best.items()
                        if k.endswith(f"_{t}")
                    },
                )
            )
        if args["ensemble"] and (folder / "metrics.csv").exists():
            for row in pd.read_csv(folder / "metrics.csv").to_dict("records"):
                if row["model"] == "ensemble":
                    rows.append(dict(name=folder.name + "_stack", **row))
    table = pd.DataFrame(rows)
    table.to_csv(root / "comparison.csv", index=False)
    print(
        table[
            [
                "name",
                "frame",
                "accuracy",
                "positive_rate",
                "auc",
                "logloss",
                "ece",
                "crps",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    compare()
