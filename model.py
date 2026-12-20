import torch, math

torch.backends.mkldnn.enabled = False
from torch import nn
import torch.nn.functional as F


def raster(a, r, h=27, w=45, velocity=True, coords=True):
    x, y, v, u = a[..., :4].unbind(-1)

    def kernel(x, n):
        z = torch.arange(n, device=x.device)
        return (-(z - x[..., None]).square() / 2).softmax(-1)

    gx = kernel((x + 10) * w / 45 - 0.5, w)
    gy = kernel((y + 26.65) * h / 53.3 - 0.5, h)
    i = torch.arange(23, device=x.device)
    off = (i < 11).expand_as(x)
    defense = ((i >= 11) & (i < 22)).expand_as(x)
    channels = [off, defense, F.pad(r == 0, (0, 1)), (i == 22).expand_as(x)]
    if velocity:
        channels.extend([v * off, u * off, v * defense, u * defense])
    weights = (
        torch.stack(channels, -1).float()
        * ((x >= -10) & (x <= 35) & (y.abs() <= 26.65))[..., None]
    )
    out = torch.einsum("npc,nph,npw->nchw", weights, gy, gx)
    if coords:
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device),
            torch.linspace(-1, 1, w, device=x.device),
            indexing="ij",
        )
        out = torch.cat([out, torch.stack([xx, yy]).expand(len(a), 2, h, w)], 1)
    return out


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.convs = nn.ModuleList(
            [nn.Conv1d(128, 128, 3, dilation=d) for _ in range(2)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(128) for _ in range(2)])

    def forward(self, x, m):
        z = x
        for conv, norm in zip(self.convs, self.norms):
            z = conv(F.pad(z.transpose(1, 2), (2 * self.d, 0))).transpose(1, 2)
            z = F.dropout(F.relu(norm(z)), 0.15, self.training) * m
        return (x + z) * m


class Model(nn.Module):
    def __init__(self, n, variant="full"):
        super().__init__()
        self.variant = variant
        c = 10 - 4 * (variant == "static") - 2 * (variant == "no_coords")
        layers = []
        for k, s in [(32, 1), (64, 2), (128, 2), (128, 1)]:
            layers.extend([nn.Conv2d(c, k, 3, s, 1), nn.GroupNorm(8, k), nn.ReLU()])
            c = k
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Linear(161 if variant == "raw" else 256, 128)
        self.blocks = (
            nn.ModuleList(Block(2**i) for i in range(5))
            if variant not in ["cnn", "lstm"]
            else nn.ModuleList()
        )
        if variant == "lstm":
            self.lstm = nn.LSTM(128, 128, batch_first=True)
        self.head = nn.Linear(128 + n, 10)

    def forward(self, a, r, m, ctx):
        b, t = a.shape[:2]
        v = self.variant
        if v == "snap_start":
            m = m.clone()
            m[:, :15] = False
        if v == "raw":
            z = self.proj(a.flatten(2))
        else:
            h, w = (54, 45) if v == "fine" else (27, 23) if v == "coarse" else (27, 45)
            x = self.encoder(
                raster(
                    a[m],
                    r[:, None].expand(-1, t, -1)[m],
                    h,
                    w,
                    v != "static",
                    v != "no_coords",
                )
            )
            z = a.new_zeros(b, t, 128)
            z[m] = self.proj(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)).float()
        z = z * m[..., None]
        x = z
        if v == "lstm":
            x = self.lstm(x)[0]
        for block in self.blocks:
            x = block(x, m[..., None])
        y = self.head(torch.cat([x, ctx[:, None].expand(-1, t, -1)], 2)).float()
        return (
            (
                y[..., 0],
                y[..., 1:4] * 10,
                F.softplus(y[..., 4:7]) * 8 + 0.2,
                y[..., 7:].log_softmax(-1),
            ),
            z,
            x,
        )


def loss(out, m, y, c):
    logit, mu, s, lw = out
    t = torch.arange(m.shape[1], device=m.device)
    last = (m * t).amax(1, keepdim=True)
    w = m * (t >= 15) * (1 + (t - 15) / 80 + 2 * (t == last))
    nll = -torch.logsumexp(
        lw
        - s.log()
        - 0.5 * ((y[:, None, None] - mu) / s) ** 2
        - 0.5 * math.log(2 * math.pi),
        -1,
    )
    bce = F.binary_cross_entropy_with_logits(
        logit, c[:, None].expand_as(logit), reduction="none"
    )
    return ((nll + bce) * w).sum() / w.sum()


def mirror(a):
    a = a.clone()
    a[..., [1, 3, 6]] *= -1
    return a
