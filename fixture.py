from dataset import *

rng = np.random.default_rng(7)
rows = []
for g in range(16):
    for j in range(6):
        t = 27 + j % 3
        f = np.zeros((116, 23, 7), np.float16)
        f[:t, :, 0] = np.r_[rng.uniform(-5, 0, 11), rng.uniform(1, 14, 11), 0]
        f[:t, :, 1] = np.r_[rng.uniform(-22, 22, 22), 0]
        f[:t, 2:6, 2] = rng.uniform(3, 9)
        f[:t, :, 0] += np.maximum(np.arange(t) - 15, 0)[:, None] * f[:t, :, 2] / 10
        f[:t, -1, 0] = np.maximum(np.arange(t) - 17, 0)
        y = int(rng.random() < 0.6)
        rows.append(
            dict(
                game=g,
                play=j,
                week=1,
                margin=g,
                teams=f"SIM {g} @ DEMO",
                frames=f,
                mask=np.arange(116) < t,
                roles=np.array(
                    [0, 1, 2, 2, 2, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 7, 7, 7, 8, 8]
                ),
                ctx=rng.random(16).astype("f"),
                yards=float(y * rng.integers(2, 22)),
                complete=y,
                zone=["MAN", "ZONE"][j % 2],
                coverage="nan",
                pressure=np.nan,
                blitz=np.nan,
            )
        )
save(Path("data/synthetic/demo.npz"), rows)
