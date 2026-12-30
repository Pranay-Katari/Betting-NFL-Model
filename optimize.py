"""Opt-in game-held-out experiments. Never writes baseline artifacts."""

import argparse, json, math, os

os.environ.setdefault("OMP_NUM_THREADS", "1")
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import optuna, joblib
from scipy.special import logit
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import subprocess, sys, tempfile
import run as base
from dataset import split
from model import Model, loss, football

times = [15, 25]
defaults = dict(
    width=128,
    depth=5,
    dropout=0.15,
    lr=0.001,
    decay=0.01,
    batch=16,
    completion=1.0,
    yards=1.0,
)


def params(trial):
    return dict(
        width=trial.suggest_categorical("width", [64, 128, 256]),
        depth=trial.suggest_int("depth", 3, 6),
        dropout=trial.suggest_float("dropout", 0.1, 0.4),
        lr=trial.suggest_float("lr", 1e-4, 0.003, log=True),
        decay=trial.suggest_float("decay", 0.001, 0.1, log=True),
        batch=trial.suggest_categorical("batch", [8, 16, 32]),
        completion=trial.suggest_categorical("completion", [0.5, 1.0, 2.0]),
        yards=trial.suggest_categorical("yards", [0.25, 0.5, 1.0]),
    )


def model(p, stage):
    return Model(
        base.d["ctx"].shape[1],
        width=p["width"],
        depth=p["depth"],
        dropout=p["dropout"],
        geometry=stage != "weighted",
        roles=stage not in ["weighted", "geometry"],
        attention=stage in ["attention", "graph"],
        graph=stage == "graph",
    ).to(base.device)


def train_net(tr, va, p, stage, folder, trial=None):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    net = model(p, stage)
    base.bs = p["batch"]
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["decay"])
    steps = math.ceil(len(tr) / base.bs) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(1, (i + 1) / max(1, 0.05 * steps))
        * (1 + math.cos(math.pi * max(0, i / steps - 0.05) / 0.95))
        / 2,
    )
    best = float("inf")
    history = []
    folder.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        net.train()
        values = []
        for j, b in base.batches(tr, True):
            opt.zero_grad()
            labels = [
                torch.as_tensor(x[j], device=base.device, dtype=torch.float32)
                for x in (base.Y, base.C)
            ]
            l = loss(
                net(*b)[0],
                b[2],
                *labels,
                early=True,
                completion=p["completion"],
                yards=p["yards"],
            )
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            sched.step()
            values.append(l.item())
        pred, _ = predict(net, va)
        # Fixed validation objective across trials, independent of task weights.
        metrics = [evaluate(va, pred[:, i], t) for i, t in enumerate(times)]
        score = np.mean([v["logloss"] + 0.02 * v["crps"] for v in metrics])
        history.append(
            dict(
                epoch=ep + 1,
                train=np.mean(values),
                objective=score,
                **{
                    f"{k}_{t}": v
                    for t, row in zip(times, metrics)
                    for k, v in row.items()
                },
            )
        )
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        print(folder, ep + 1, score, flush=True)
        if score < best:
            best = score
            at = ep
            torch.save(net.state_dict(), folder / "best.pt")
        if trial is not None:
            trial.report(score, ep)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if ep - at >= args.patience:
            break
    net.load_state_dict(
        torch.load(folder / "best.pt", map_location=base.device, weights_only=True)
    )
    return net, best


@torch.no_grad()
def predict(net, ids):
    net.eval()
    pred = []
    emb = []
    for j, b in base.batches(ids):
        a, r, m, c = b
        (l, u, s, w), z, h = net(a[:, :26], r, m[:, :26], c)
        ix = [15, min(25, l.size(1) - 1)]
        pred.append(
            torch.cat([l.sigmoid()[..., None], u, s, w.exp()], 2)[:, ix].cpu().numpy()
        )
        emb.append(h[:, ix].cpu().numpy())
    return np.concatenate(pred), np.concatenate(emb)


def evaluate(ids, p, t):
    ok = base.d["mask"][ids, t]
    a = base.scores(ids[ok], p[ok].astype(float))
    return dict(
        base.summarize(a),
        accuracy=float(((a.q >= 0.5) == a.c).mean()),
        positive_rate=float((a.q >= 0.5).mean()),
        n=len(a),
    )


def folds(ids, games):
    for i, j in GroupKFold(3).split(ids, groups=games[ids]):
        yield ids[i], ids[j]


def branch(net, tr, ids, path):
    # Fit fold-local regimes and trees. Semantic ordering by mean QB distance.
    _, ztr = predict(net, tr)
    p, z = predict(net, ids)
    features = []
    for i, t in enumerate(times):
        ok = base.d["mask"][tr, t]
        fit = tr[ok]
        x = features_at(t)
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "input.npz", Path(tmp) / "output.npy"
            np.savez(source, x=x[fit], c=base.C[fit], y=base.Y[fit], query=x[ids])
            subprocess.run(
                [
                    sys.executable,
                    Path(__file__).with_name("trees.py"),
                    source,
                    target,
                    path / f"tree{t}",
                    str(args.seed),
                ],
                check=True,
                timeout=180,
            )
            trees = np.load(target)
        scale = StandardScaler().fit(ztr[ok, i])
        from sklearn.decomposition import PCA

        pc = PCA(n_components=min(10, len(fit) - 1), random_state=args.seed).fit(
            scale.transform(ztr[ok, i])
        )
        v = pc.transform(scale.transform(ztr[ok, i]))
        gm = GaussianMixture(
            4, covariance_type="diag", n_init=10, random_state=args.seed
        ).fit(v)
        order = np.argsort(
            np.average(
                np.broadcast_to(x[fit, -10, None], (len(fit), 4)),
                axis=0,
                weights=gm.predict_proba(v),
            )
        )
        prob = gm.predict_proba(pc.transform(scale.transform(z[:, i])))[:, order]
        joblib.dump((scale, pc, gm, order), path / f"branch{t}.joblib")
        features.append(np.c_[p[:, i], trees, prob])
    return np.stack(features, axis=1)


def features_at(t):
    a = torch.as_tensor(base.d["frames"][:, t : t + 1]).float()
    g = football(a, torch.as_tensor(base.d["roles"]))[:, 0].numpy()
    return np.c_[base.engineered(t), g]


def stack_x(x):
    return np.c_[logit(x[:, [0, 10]].clip(0.00001, 0.99999)), x[:, 12:]]


def fit_stack(x, j):
    clf = LogisticRegression(C=0.5).fit(stack_x(x), base.C[j])
    y = base.Y[j, None]
    mu, s, w = np.split(x[:, 1:10], 3, axis=1)
    sigma = max(0.5, np.sqrt(np.mean((y[:, 0] - x[:, 11]) ** 2)))
    nn_density = (w * norm.pdf(y, mu, s)).sum(1)
    tree_density = norm.pdf(y[:, 0], x[:, 11], sigma)
    alpha = minimize_scalar(
        lambda a: -np.log(a * nn_density + (1 - a) * tree_density + 1e-30).mean(),
        bounds=(0, 1),
        method="bounded",
    ).x
    return clf, sigma, alpha


def combine(stack, x):
    clf, sigma, alpha = stack
    return np.c_[
        clf.predict_proba(stack_x(x))[:, 1],
        x[:, 1:4],
        x[:, 11],
        x[:, 4:7],
        np.full(len(x), sigma),
        alpha * x[:, 7:10],
        np.full(len(x), 1 - alpha),
    ]


def ensemble(tr, va, ids, p, folder):
    oof = np.full((len(base.Y), 2, 16), np.nan)
    for k, (fit, held) in enumerate(folds(tr, base.d["game"])):
        sub = folder / f"fold{k}"
        # Outer validation is never used to fit the stack or choose fold checkpoints.
        inner, stop = next(folds(fit, base.d["game"]))
        net, _ = train_net(inner, stop, p, args.stage, sub)
        oof[held] = branch(net, inner, held, sub)
        np.savez(sub / "indices.npz", fit=inner, stop=stop, held=held)
    np.savez(folder / "oof.npz", indices=tr, features=oof[tr])
    net, _ = train_net(tr, va, p, args.stage, folder)
    x = branch(net, tr, ids, folder)
    outputs = []
    for i, t in enumerate(times):
        j = tr[base.d["mask"][tr, t]]
        stack = fit_stack(oof[j, i], j)
        joblib.dump(stack, folder / f"stack{t}.joblib")
        outputs.append(combine(stack, x[:, i]))
    return np.stack(outputs, 1), x[:, :, :10]


def main():
    global args
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=["weighted", "geometry", "roles", "attention", "graph"],
        default="roles",
    )
    parser.add_argument("--epochs", type=int, choices=range(1, 101), default=40)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fold", type=int, choices=range(3), default=0)
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--params", type=Path)
    parser.add_argument("--ensemble", action="store_true")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not args.name.isidentifier():
        parser.error("Use an identifier as experiment name")
    if args.tune and (args.test or args.ensemble):
        parser.error("Tune only on validation")
    root = Path("data/synthetic" if args.demo else "data/processed")
    chunks = [dict(np.load(f)) for f in sorted(root.glob("*.npz"))]
    base.d = {k: np.concatenate([a[k] for a in chunks]) for k in chunks[0]}
    base.Y, base.C = base.d["yards"], base.d["complete"]
    show, test, va, tr = split(base.d, args.fold)
    ids = test if args.test else va
    folder = Path("reports/experiments") / args.name
    folder.mkdir(parents=True, exist_ok=False)
    p = defaults.copy()
    if args.params:
        p.update(json.loads(args.params.read_text()))
    if args.demo:
        p.update(width=64, batch=4)
    (folder / "config.json").write_text(
        json.dumps(
            dict(args=vars(args), params=p, device=base.device), default=str, indent=2
        )
    )
    np.savez(folder / "split.npz", train=tr, validation=va, test=test, showcase=show)
    if args.tune:
        study = optuna.create_study(
            sampler=optuna.samplers.TPESampler(seed=args.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=3),
            storage=f"sqlite:///{folder}/study.db",
        )
        study.optimize(
            lambda trial: train_net(
                tr, va, params(trial), args.stage, folder / str(trial.number), trial
            )[1],
            n_trials=args.tune,
        )
        (folder / "best.json").write_text(json.dumps(study.best_params, indent=2))
        return
    if args.ensemble:
        pred, single = ensemble(tr, va, ids, p, folder)
        results = {"ensemble": pred, "network": single}
    else:
        net, _ = train_net(tr, va, p, args.stage, folder)
        results = {"network": predict(net, ids)[0]}
    np.savez_compressed(
        folder / "outputs.npz",
        indices=ids,
        valid=base.d["mask"][ids][:, times],
        **results,
    )
    rows = [
        dict(
            model=name,
            frame=t,
            split="test" if args.test else "validation",
            **evaluate(ids, pred[:, i], t),
        )
        for name, pred in results.items()
        for i, t in enumerate(times)
    ]
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
