import numpy as np, pandas as pd, yaml, json, re
from pathlib import Path
from collections import Counter

cfg = yaml.safe_load(Path("config.yaml").read_text())
c = cfg["columns"]
keys = [c["game"], c["play"]]
roles = ["QB", "RB", "WR", "TE", "OL", "DL", "LB", "CB", "S"]
pos = {
    v: i
    for i, g in enumerate(
        [
            "QB",
            "RB FB HB",
            "WR",
            "TE",
            "OL C G T OT OG LG RG LT RT",
            "DL DE DT NT EDGE",
            "LB ILB OLB MLB",
            "CB DB",
            "S FS SS",
        ]
    )
    for v in g.split()
}
context = [
    "down",
    "yardsToGo",
    "absoluteYardlineNumber",
    "gameClock",
    "quarter",
    "preSnapHomeScore",
    "preSnapVisitorScore",
    "offenseFormation",
    "personnelO",
]


def normalize(a, left, los):
    a = a.astype(float).copy()
    if left:
        a[..., 0] = 120 - a[..., 0]
        a[..., 1] = 53.3 - a[..., 1]
        a[..., 4:6] += 180
    a[..., 0] -= los
    a[..., 1] -= 26.65
    x, y, s, acc, d, o = np.moveaxis(a, -1, 0)
    d, o = np.deg2rad(d), np.deg2rad(o)
    return np.stack([x, y, s * np.sin(d), s * np.cos(d), acc, np.sin(o), np.cos(o)], -1)


def features(p, home, left):
    down, dist, line, clock, q, h, v, formation, personnel = [
        p.get(k, np.nan) for k in context
    ]
    m, s = str(clock).split(":")[:2]
    return np.nan_to_num(
        np.array(
            [
                down / 4,
                dist / 10,
                ((120 - line if left else line) - 60) / 50,
                (60 * int(m) + int(s)) / 900,
                q / 4,
                (h - v) * (1 if home else -1) / 20,
                *[
                    formation == f
                    for f in [
                        "SHOTGUN",
                        "SINGLEBACK",
                        "EMPTY",
                        "I_FORM",
                        "PISTOL",
                        "JUMBO",
                        "WILDCAT",
                    ]
                ],
                *[
                    int((re.search(r"(\d+) " + r, str(personnel)) or [0, 0])[1])
                    for r in ["RB", "TE", "WR"]
                ],
            ],
            np.float32,
        )
    )


def pack(g, p, game, positions):
    snap = g.loc[g.event == c["snap"], "frameId"].unique()
    if len(snap) != 1:
        return "snap"
    t = int(snap[0])
    ends = g.loc[(g.frameId >= t) & g.event.isin(c["terminals"]), "frameId"]
    if ends.empty:
        return "terminal"
    e = int(ends.min())
    if not 8 <= e - t <= 100:
        return "length"
    g = g[g.frameId.between(t - 15, e)].copy()
    start = int(g.frameId.min())
    g["id"] = g.nflId.fillna(-1)
    g["side"] = np.where(
        g.club == "football", 2, (g.club != p.possessionTeam).astype(int)
    )
    g["role"] = g.id.map(positions).map(pos).fillna(9)
    g = g.sort_values(["frameId", "side", "role", "id"])
    if (
        len(g) != 23 * (e - start + 1)
        or g.duplicated(["frameId", "id"]).any()
        or g[["x", "y"]].isna().any().any()
    ):
        return "tracking"
    ids = g.id.to_numpy().reshape(-1, 23)
    if (
        not (ids == ids[0]).all()
        or not (g.side.to_numpy().reshape(-1, 23) == [0] * 11 + [1] * 11 + [2]).all()
    ):
        return "roster"
    left = g.playDirection.iloc[0] == "left"
    a = g[["x", "y", "s", "a", "dir", "o"]].fillna(0).to_numpy().reshape(-1, 23, 6)
    los = p.absoluteYardlineNumber
    if not np.isfinite(los):
        los = a[t - start, -1, 0]
    a = normalize(a, left, 120 - los if left else los)
    f = np.zeros((116, 23, 7), np.float16)
    mask = np.zeros(116, bool)
    sl = slice(15 + start - t, 16 + e - t)
    f[sl] = a
    mask[sl] = True
    return dict(
        frames=f,
        mask=mask,
        roles=g.role.iloc[:22].to_numpy(np.int8),
        ctx=features(p, p.possessionTeam == game.homeTeamAbbr, left),
        game=int(p.name[0]),
        play=int(p.name[1]),
        week=int(game.week),
        teams=f"{game.visitorTeamAbbr} @ {game.homeTeamAbbr}",
        margin=abs(game.homeFinalScore - game.visitorFinalScore),
        yards=float(p[c["yards"]]),
        complete=int(p[c["result"]] == "C"),
        zone=str(p.get(c["zone"], np.nan)),
        coverage=str(p.get(c["coverage"], np.nan)),
        pressure=p.get("pressure", np.nan),
        blitz=p.get("blitz", np.nan),
    )


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def prepare():
    root = Path("data/raw")
    if not (root / "games.csv").exists() and Path("archive (2)/games.csv").exists():
        root = Path("archive (2)")
    read = lambda n: pd.read_csv(root / (n + ".csv"))
    games = read("games").set_index(keys[0])
    players = read("players")
    positions = dict(zip(players.nflId, players.position))
    plays = read("plays")
    print(plays.columns.tolist(), plays[c["result"]].value_counts())
    keep = (
        plays[c["result"]].isin(["C", "I", "IN"])
        & plays[c["yards"]].notna()
        & ~plays.playDescription.str.contains(
            r"no play|spik(?:e|ed|es)|kneel|fake punt", case=False, na=False
        )
    )
    for k in ["playNullifiedByPenalty", "isSTPlay", "qbSpike", "qbKneel"]:
        if k in plays:
            keep &= ~plays[k].astype(str).isin(["Y", "1", "True", "1.0"])
    plays = plays[keep].set_index(keys)
    if (root / "player_play.csv").exists():
        pp = read("player_play").groupby(keys)
        if c["pressure"] in pp.obj:
            plays["pressure"] = pp[c["pressure"]].max()
        if "wasInitialPassRusher" in pp.obj:
            plays["blitz"] = (pp.wasInitialPassRusher.sum(min_count=1) >= 5).astype(
                float
            )
    files = sorted(root.glob("tracking_week_*.csv"))
    if not files:
        raise FileNotFoundError("Missing tracking_week_N.csv")
    for path in files:
        rows = []
        counts = Counter()
        carry = pd.DataFrame()

        def consume(chunk):
            for key, g in chunk.groupby(keys, sort=False):
                if key not in plays.index:
                    continue
                game = games.loc[key[0]]
                if game.get("gameType", "REG") != "REG":
                    continue
                r = pack(g, plays.loc[key], game, positions)
                if isinstance(r, str):
                    counts[r] += 1
                else:
                    rows.append(r)

        for chunk in pd.read_csv(
            path,
            chunksize=200000,
            usecols=keys
            + [
                "frameId",
                "event",
                "club",
                "nflId",
                "playDirection",
                "x",
                "y",
                "s",
                "a",
                "dir",
                "o",
            ],
        ):
            chunk = pd.concat([carry, chunk])
            last = (chunk[keys] == chunk[keys].iloc[-1]).all(axis=1)
            consume(chunk[~last])
            carry = chunk[last]
        consume(carry)
        print(path, len(rows), counts)
        if rows:
            save(Path("data/processed") / (path.stem + ".npz"), rows)


def split(d, fold):
    games, idx = np.unique(d["game"], return_index=True)
    if len(games) < 4:
        raise ValueError("Need at least four games")
    show = min(
        idx,
        key=lambda i: (
            "PHI" not in d["teams"][i] or "PIT" not in d["teams"][i],
            d["margin"][i],
            d["game"][i],
        ),
    )
    groups = [[d["game"][show]], [], [], []]
    rng = np.random.default_rng(123)
    for w in np.unique(d["week"]):
        a = games[(d["week"][idx] == w) & (games != groups[0][0])]
        rng.shuffle(a)
        n = max(1, round(0.15 * len(a)))
        for j, v in enumerate(np.roll(a, fold * n)):
            groups[1 if j < n else 2 if j < 2 * n else 3].append(v)
    if not all(map(len, groups)):
        a = np.roll(games[games != groups[0][0]], fold)
        groups = [groups[0], a[:1], a[1:2], a[2:]]
    return [np.flatnonzero(np.isin(d["game"], g)) for g in groups]


if __name__ == "__main__":
    prepare()
