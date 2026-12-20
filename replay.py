import numpy as np, json, pandas as pd


def render(out, d, show, train, P, prob, demo):
    plays = []
    lab = prob.argmax(1)
    for i in show[np.argsort(d["play"][show])]:
        ix = np.flatnonzero(d["mask"][i])
        a = P[i, ix]
        yards = (a[:, 1:4] * a[:, 7:]).sum(1)
        k = lab[i]
        tr = train[lab[train] == k]
        zones = pd.Series(d["zone"][tr]).replace("nan", np.nan).dropna()
        mode = zones.mode().iloc[0] if len(zones) else ""
        plays.append(
            dict(
                id=int(d["play"][i]),
                team=str(d["teams"][i]),
                xy=d["frames"][i, ix, :, :2].astype(float).round(2).tolist(),
                snap=int(np.sum(ix < 15)),
                q=a[:, 0].round(4).tolist(),
                y=yards.round(2).tolist(),
                actual=float(d["yards"][i]),
                caught=int(d["complete"][i]),
                label=f'Cluster {k} · {prob[i,k]:.0%} posterior · training average {d["yards"][tr].mean():.1f} yd · {d["complete"][tr].mean():.0%} complete {mode}',
                diff=bool(mode and d["zone"][i] != "nan" and mode != d["zone"][i]),
            )
        )
    from pathlib import Path

    html = (
        Path("replay.html")
        .read_text()
        .replace("DATA_HERE", json.dumps(plays, allow_nan=False).replace("</", "<\\/"))
        .replace("TITLE_HERE", "Synthetic demonstration" if demo else "Held-out game")
    )
    (out / "index.html").write_text(html)
