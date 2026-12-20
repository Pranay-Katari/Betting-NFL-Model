import unittest
from dataset import *
from model import *

torch.set_num_threads(2)


class Tests(unittest.TestCase):
    def test_causal(self):
        torch.manual_seed(4)
        a = torch.randn(2, 20, 23, 7)
        b = a.clone()
        b[:, 17:] += 5
        args = (
            torch.zeros(2, 22, dtype=torch.long),
            torch.ones(2, 20, dtype=torch.bool),
            torch.randn(2, 16),
        )
        with torch.no_grad():
            for v in cfg["variants"]:
                net = Model(16, v).eval()
                for x, y in zip(net(a, *args)[0], net(b, *args)[0]):
                    torch.testing.assert_close(x[:, :17], y[:, :17])

    def test_normal(self):
        a = np.array([[22, 13, 5, 1, 30, 90]])
        b = np.array([[98, 40.3, 5, 1, 210, 270]])
        np.testing.assert_allclose(
            normalize(a, False, 20), normalize(b, True, 20), atol=1e-6
        )

    def test_raster(self):
        a = torch.zeros(1, 23, 7)
        a[:, :, 0] = 40
        a[0, 0, 0] = 0.5
        z = raster(a, torch.arange(22)[None])[0, 0]
        self.assertAlmostEqual(z.sum().item(), 1, places=5)
        self.assertEqual(z.argmax().item(), 13 * 45 + 10)

    def test_split(self):
        d = dict(
            game=np.repeat(np.arange(16), 2),
            week=np.ones(32),
            teams=np.array(["A"] * 32),
            margin=np.arange(32),
        )
        for f in range(3):
            ids = [set(d["game"][j]) for j in split(d, f)]
            self.assertEqual(sum(map(len, ids)), 16)
            self.assertEqual(len(set.union(*ids)), 16)

    def test_inputs(self):
        self.assertFalse(
            set(context)
            & set(
                [
                    "passResult",
                    "yardsGained",
                    "pff_manZone",
                    "playResult",
                    "expectedPointsAdded",
                ]
            )
        )

    def test_pack(self):
        g = pd.DataFrame(
            dict(
                frameId=np.repeat(np.arange(12), 23),
                nflId=np.tile([*range(22), np.nan], 12),
                club=(["A"] * 11 + ["B"] * 11 + ["football"]) * 12,
                playDirection="right",
                x=30,
                y=24,
                s=1,
                a=0,
                dir=0,
                o=0,
                event=np.repeat(
                    ["", "ball_snap"] + [""] * 8 + ["pass_outcome_caught", ""], 23
                ),
            )
        )
        p = pd.Series(
            dict(
                possessionTeam="A",
                absoluteYardlineNumber=30,
                gameClock="04:21",
                passResult="C",
                yardsGained=17,
            ),
            name=(1, 2),
        )
        game = pd.Series(
            dict(
                homeTeamAbbr="A",
                visitorTeamAbbr="B",
                week=1,
                homeFinalScore=7,
                visitorFinalScore=0,
            )
        )
        row = pack(g, p, game, {0: "QB"})
        self.assertEqual(row["mask"].sum(), 11)
        self.assertEqual(pack(g.drop(index=101), p, game, {0: "QB"}), "tracking")

    def test_overfit(self):
        torch.manual_seed(2)
        net = Model(16)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0001)
        x = torch.randn(2, 18, 23, 7)
        r = torch.arange(22)[None].repeat(2, 1)
        m = torch.ones(2, 18, dtype=torch.bool)
        ctx = torch.randn(2, 16)
        values = []
        for _ in range(30):
            opt.zero_grad()
            l = loss(net(x, r, m, ctx)[0], m, torch.tensor([1.0, 1.0]), torch.ones(2))
            l.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            values.append(l.item())
        self.assertLess(np.mean(values[-3:]), values[0])
