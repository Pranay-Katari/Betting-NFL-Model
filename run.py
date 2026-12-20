from dataset import *
from model import *
import sys, subprocess, joblib, os
from scipy.special import ndtr, expit
from scipy.stats import kruskal
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    adjusted_rand_score as ari,
    normalized_mutual_info_score as nmi,
    roc_auc_score,
    silhouette_score,
)
from sklearn.ensemble import (
    HistGradientBoostingRegressor as Reg,
    HistGradientBoostingClassifier as Clf,
)
from threadpoolctl import threadpool_limits

torch.set_num_threads(4)
threadpool_limits(2)
demo = "--demo" in sys.argv
pilot = "--pilot" in sys.argv
if pilot:
    cfg.update(epochs=1, batch=8, bootstrap=50)
device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() and not demo else "cpu"
)


def batches(ix, train=False):
    ix = np.random.permutation(ix) if train else ix
    for i in range(0, len(ix), bs):
        j = ix[i : i + bs]
        t = np.where(d["mask"][j])[1].max() + 1
        a, r, m, x = [
            torch.as_tensor(v, device=device)
            for v in [
                d["frames"][j, :t].astype("f"),
                d["roles"][j],
                d["mask"][j, :t],
                d["ctx"][j],
            ]
        ]
        if train:
            a = torch.where(
                torch.rand(len(j), 1, 1, 1, device=device) < 0.5, mirror(a), a
            )
            a[..., :2] += torch.randn_like(a[..., :2]) * 0.1
        yield j, (a, r, m, x)


def fit():
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    epochs = 1 if demo else cfg["epochs"]
    steps = epochs * math.ceil(len(train) / bs)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(1, (i + 1) / max(1, 0.05 * steps))
        * (1 + math.cos(math.pi * max(0, i / steps - 0.05) / 0.95))
        / 2,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    best = np.inf
    hist = []
    for ep in range(epochs):
        losses = []
        for mode, ix in [(True, train), (False, val)]:
            net.train(mode)
            vals = []
            for j, args in batches(ix, mode):
                opt.zero_grad()
                with torch.set_grad_enabled(mode), torch.autocast(
                    "cuda", enabled=device == "cuda"
                ):
                    l = loss(
                        net(*args)[0],
                        args[2],
                        *[
                            torch.tensor(v[j], device=device, dtype=torch.float32)
                            for v in [Y, C]
                        ],
                    )
                if mode:
                    scaler.scale(l).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
                    scaler.step(opt)
                    scaler.update()
                    schedule.step()
                vals.append(l.item())
            losses.append(np.mean(vals))
        hist.append(losses)
        print(ep, losses, flush=True)
        pd.DataFrame(hist, columns=["train", "validation"]).to_csv(out / "loss.csv")
        if losses[1] < best:
            best = losses[1]
            at = ep
            torch.save(net.state_dict(), out / "model.pt")
        elif ep - at >= cfg["patience"]:
            break


@torch.no_grad()
def predict():
    net.load_state_dict(
        torch.load(out / "model.pt", map_location=device, weights_only=True)
    )
    net.eval()
    P = np.zeros((len(Y), 116, 10))
    Z = np.zeros((len(Y), 2, 128))
    for j, args in batches(np.arange(len(Y))):
        (l, u, s, w), z, h = net(*args)
        P[j, : l.size(1)] = (
            torch.cat([l.sigmoid()[..., None], u, s, w.exp()], 2).cpu().numpy()
        )
        Z[j, 0] = z[:, 15].cpu().numpy()
        if h.size(1) > 25:
            Z[j, 1] = h[:, 25].cpu().numpy()
    return P, Z


def engineered(t):
    a = d["frames"][:, t].astype(float)
    qb = (d["roles"] == 0).argmax(1)
    off = a[:, :11, :2]
    de = a[:, 11:22, :2]
    dist = np.linalg.norm(off[:, :, None] - de[:, None], axis=-1).min(2)
    rec = np.isin(d["roles"][:, :11], [1, 2, 3])
    return np.c_[
        d["ctx"],
        ((abs(de[:, :, 1]) < 5) & (de[:, :, 0] < 6)).sum(1),
        off[np.arange(len(Y)), qb, 0],
        dist[np.arange(len(Y)), qb],
        np.sort(np.where(rec, dist, 99))[:, :6],
        np.linalg.norm(d["frames"][:, :15, :11, 2:4].astype(float), axis=-1).max(
            (1, 2)
        ),
    ]


def cluster(z, t):
    tr = train[d["mask"][train, t]]
    va = val[d["mask"][val, t]]
    te = test[d["mask"][test, t]]
    scale = StandardScaler().fit(z[tr])
    x = scale.transform(z)
    pca = PCA(n_components=min(20, len(tr) - 1), random_state=seed).fit(x[tr])
    n = max(10, 1 + np.searchsorted(pca.explained_variance_ratio_.cumsum(), 0.9))
    x = pca.transform(x)[:, : min(n, 20)]
    scores = []
    best = np.inf
    for cov in ["diag", "full"]:
        for k in range(2, min(13, len(tr))):
            g = GaussianMixture(
                k, covariance_type=cov, n_init=10, random_state=seed, reg_covar=1e-4
            ).fit(x[tr])
            b = g.bic(x[tr])
            labels = g.predict(x[tr])
            sil = (
                silhouette_score(
                    x[tr], labels, sample_size=min(1500, len(tr)), random_state=seed
                )
                if 1 < len(set(labels)) < len(tr)
                else np.nan
            )
            scores.append(
                dict(k=k, cov=cov, bic=b, validation=g.score(x[va]), silhouette=sil)
            )
            if b < best:
                best = b
                model = g
    pd.DataFrame(scores).to_csv(out / f"grid{t}.csv")
    joblib.dump((scale, pca, x.shape[1], model), out / f"gmm{t}.joblib")
    prob = model.predict_proba(x)
    lab = prob.argmax(1)
    prob[~d["mask"][:, t]] = np.nan
    stats = {}
    for name in ["zone", "coverage"]:
        a = te[~np.isin(d[name][te], ["nan", "", "None"])]
        if name == "zone":
            a = a[np.isin(d[name][a], ["Man", "Zone", "MAN", "ZONE"])]
        if len(a):
            stats[name] = [ari(d[name][a], lab[a]), nmi(d[name][a], lab[a])]
            pd.crosstab(lab[a], d[name][a]).to_csv(out / f"{name}{t}.csv")
    stab = []
    for i in range(3 if demo else 20):
        other = GaussianMixture(
            model.n_components,
            covariance_type=model.covariance_type,
            n_init=10,
            random_state=i,
            reg_covar=1e-4,
        ).fit(x[np.random.choice(tr, len(tr))])
        stab.append(ari(lab[te], other.predict(x[te])))
    stats["bootstrap_ari"] = np.mean(stab)
    groups = [Y[te][lab[te] == k] for k in np.unique(lab[te])]
    if len(groups) > 1 and np.ptp(Y[te]):
        h, p = kruskal(*groups)
        stats.update(
            H=h, p=p, epsilon2=(h - len(groups) + 1) / max(1, len(te) - len(groups))
        )
    (out / f"validity{t}.json").write_text(json.dumps(stats, indent=2))
    frame = pd.DataFrame(
        {
            k: d[k]
            for k in ["game", "play", "yards", "complete", "pressure", "blitz", "zone"]
        }
    )
    frame["cluster"] = lab
    frame["man"] = frame.zone.str.upper().map(
        {"MAN": 1, "ZONE": 0, "MAN_COVERAGE": 1, "ZONE_COVERAGE": 0}
    )
    frame["nearest_receiver_gap"] = engineered(t)[:, -7]
    frame.iloc[tr].groupby("cluster").agg(
        {
            "play": "size",
            "yards": "mean",
            "complete": "mean",
            "pressure": "mean",
            "blitz": "mean",
            "man": "mean",
            "nearest_receiver_gap": "mean",
        }
    ).to_csv(out / f"profiles{t}.csv")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(model.n_components, 1, figsize=(5, 3 * model.n_components))
    for k, ax in enumerate(axes):
        ids = tr[lab[tr] == k]
        img = np.zeros((27, 45))
        for j in np.array_split(ids, 1 + len(ids) // 128):
            if len(j):
                a = raster(
                    torch.tensor(d["frames"][j, 15]).float(),
                    torch.tensor(d["roles"][j]),
                )
                img += (a[:, 0] - a[:, 1]).sum(0).numpy()
        ax.imshow(img / max(len(ids), 1), cmap="RdBu")
        ax.set_title(f"Cluster {k}")
    fig.tight_layout()
    fig.savefig(out / f"clusters{t}.png")
    plt.close(fig)
    return prob


def scores(j, p):
    q = p[:, 0].clip(1e-7, 1 - 1e-7)
    u, s, w = np.split(p[:, 1:], 3, axis=1)
    y = Y[j]
    c = C[j]
    err = (u * w).sum(1) - y

    def A(a, b):
        return a * (2 * ndtr(a / b) - 1) + b * np.sqrt(2 / np.pi) * np.exp(
            -0.5 * (a / b) ** 2
        )

    crps = (w * A(y[:, None] - u, s)).sum(1) - 0.5 * (
        w[:, :, None]
        * w[:, None]
        * A(u[:, :, None] - u[:, None], np.hypot(s[:, :, None], s[:, None]))
    ).sum((1, 2))
    pit = abs((w * ndtr((y[:, None] - u) / s)).sum(1) - 0.5)
    return pd.DataFrame(
        dict(
            game=d["game"][j],
            q=q,
            c=c,
            mse=err**2,
            mae=abs(err),
            crps=crps,
            cover50=pit <= 0.25,
            cover90=pit <= 0.45,
            logloss=-c * np.log(q) - (1 - c) * np.log1p(-q),
            brier=(c - q) ** 2,
        )
    )


def summarize(a):
    v = a.iloc[:, 3:].mean().to_dict()
    v["rmse"] = np.sqrt(v.pop("mse"))
    v["auc"] = roc_auc_score(a.c, a.q) if a.c.nunique() > 1 else np.nan
    v["ece"] = (a.q - a.c).groupby((a.q * 10).astype(int)).sum().abs().sum() / len(a)
    return v


def baseline(x, t):
    tr = train[d["mask"][train, t]]
    if x is None:
        q, u, s = (
            np.full(len(Y), C[tr].mean()),
            np.full(len(Y), Y[tr].mean()),
            Y[tr].std(),
        )
    else:
        reg = Reg(random_state=seed, early_stopping=False).fit(x[tr], Y[tr])
        u = reg.predict(x)
        q = (
            Clf(random_state=seed, early_stopping=False)
            .fit(x[tr], C[tr])
            .predict_proba(x)[:, 1]
        )
        a = val[d["mask"][val, t]]
        s = np.sqrt(np.mean((Y[a] - u[a]) ** 2))
    return np.c_[
        q,
        u,
        np.zeros((len(Y), 2)),
        np.full((len(Y), 3), max(0.2, s)),
        np.ones(len(Y)),
        np.zeros((len(Y), 2)),
    ]


def evaluate():
    import matplotlib.pyplot as plt

    curve = []
    for t in range(15, 116):
        j = test[d["mask"][test, t]]
        if len(j):
            curve.append(
                dict(
                    seconds=(t - 15) / 10, count=len(j), **summarize(scores(j, P[j, t]))
                )
            )
    pd.DataFrame(curve).to_csv(out / "running.csv")
    report = [
        "# "
        + (
            "Synthetic pipeline check — no NFL performance claims"
            if demo
            else "Held-out pass prediction"
        ),
        f"{len(train)} training plays, {len(test)} test plays. Intervals resample whole games. Negative paired differences favor the neural model.",
    ]
    for t in [15, 25]:
        j = test[d["mask"][test, t]]
        preds = {
            "network": P[:, t],
            "average": baseline(None, t),
            "situation": baseline(d["ctx"][:, :5], t),
            "tracking": baseline(engineered(t), t),
            "tracking_gmm": baseline(np.c_[engineered(t), probs[t]], t),
        }
        tables = {k: scores(j, v[j]).reset_index(drop=True) for k, v in preds.items()}
        for k, a in tables.items():
            bins = a.groupby((a.q * 10).astype(int))[["q", "c"]].mean()
            plt.plot(bins.q, bins.c, "o-", label=k)
        plt.plot([0, 1], [0, 1], "k--")
        plt.legend()
        plt.xlabel("Predicted")
        plt.ylabel("Observed")
        plt.savefig(out / f"reliability{t}.png")
        plt.close()

        def stats(ix):
            b = pd.DataFrame({k: summarize(a.iloc[ix]) for k, a in tables.items()})
            b["delta"] = b.network - b.tracking
            b["gmm_delta"] = b.tracking_gmm - b.tracking
            return b.stack()

        ids = list(tables["network"].groupby("game").indices.values())
        draws = pd.DataFrame(
            [
                stats(
                    np.concatenate(
                        [ids[i] for i in np.random.randint(len(ids), size=len(ids))]
                    )
                )
                for _ in range(10 if demo else cfg["bootstrap"])
            ]
        )
        res = pd.concat(
            [stats(np.arange(len(j))), draws.quantile(0.025), draws.quantile(0.975)],
            axis=1,
            keys=["estimate", "low", "high"],
        )
        res.to_csv(out / f"metrics{t}.csv")
        report.extend(
            [
                f"## {(t-15)/10} seconds after snap",
                "",
                "~~~",
                res.to_string(),
                "~~~",
                "Both upper bounds below zero: "
                + str(
                    all(res.loc[(k, "delta"), "high"] < 0 for k in ["crps", "logloss"])
                ),
            ]
        )
    (out / "evaluation.md").write_text("\n\n".join(report))


if __name__ == "__main__":
    root = Path("data/synthetic" if demo else "data/processed")
    parts = [dict(np.load(p)) for p in sorted(root.glob("tracking_week_1.npz" if pilot else "*.npz"))]
    if not parts:
        raise SystemExit("Run dataset.py or fixture.py first")
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    Y, C = d["yards"], d["complete"]
    bs = 4 if demo else cfg["batch"]
    grid = "--grid" in sys.argv
    for fold in range(cfg["folds"] if grid else 1):
        show, test, val, train = split(d, fold)
        for seed in cfg["seeds"] if grid else cfg["seeds"][:1]:
            for variant in cfg["variants"] if grid else ["full"]:
                out = (
                    Path("reports")
                    / ("synthetic" if demo else "pilot" if pilot else "nfl")
                    / f"{variant}-{seed}-{fold}"
                )
                out.mkdir(parents=True, exist_ok=True)
                np.random.seed(seed)
                torch.manual_seed(seed)
                commit = subprocess.run(
                    ["git", "rev-parse", "HEAD"], capture_output=True, text=True
                ).stdout.strip()
                (out / "run.json").write_text(
                    json.dumps(
                        dict(
                            config=cfg,
                            commit=commit,
                            device=device,
                            splits=[
                                np.unique(d["game"][j]).tolist()
                                for j in [show, test, val, train]
                            ],
                        ),
                        indent=2,
                    )
                )
                net = Model(d["ctx"].shape[1], variant).to(device)
                if "--evaluate" not in sys.argv:
                    fit()
                P, Z = predict()
                probs = {t: cluster(Z[:, i], t) for i, t in enumerate([15, 25])}
                np.savez_compressed(
                    out / "predictions.npz",
                    game=d["game"],
                    play=d["play"],
                    mask=d["mask"],
                    pred=P,
                    snap=probs[15],
                    early=probs[25],
                )
                evaluate()
                from replay import render

                render(out, d, show, train, P, probs[15], demo)
