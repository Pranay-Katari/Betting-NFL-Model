import torch, math

torch.backends.mkldnn.enabled = False
from torch import nn
import torch.nn.functional as F


def raster(a, r, h=27, w=45, velocity=True, coords=True, roles=False):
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
    if roles:
        channels.extend(F.pad(r == code, (0, 1)) for code in range(1, 9))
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
    def __init__(self, d, width=128, dropout=0.15):
        super().__init__()
        self.d = d
        self.convs = nn.ModuleList(
            [nn.Conv1d(width, width, 3, dilation=d) for _ in range(2)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(2)])
        self.dropout = dropout

    def forward(self, x, m):
        z = x
        for conv, norm in zip(self.convs, self.norms):
            z = conv(F.pad(z.transpose(1, 2), (2 * self.d, 0))).transpose(1, 2)
            z = F.dropout(F.relu(norm(z)), self.dropout, self.training) * m
        return (x + z) * m


class Model(nn.Module):
    def __init__(
        self,
        n,
        variant="full",
        *,
        width=128,
        depth=5,
        dropout=0.15,
        roles=False,
        attention=False,
        geometry=False,
        graph=False
    ):
        super().__init__()
        self.variant = variant
        c = 10 - 4 * (variant == "static") - 2 * (variant == "no_coords")
        self.roles, self.geometry, self.width = roles, geometry, width
        c += 8 * roles
        layers = []
        for k, s in [(32, 1), (64, 2), (128, 2), (128, 1)]:
            layers.extend([nn.Conv2d(c, k, 3, s, 1), nn.GroupNorm(8, k), nn.ReLU()])
            c = k
        self.encoder = nn.Sequential(*layers)
        self.proj = nn.Linear(161 if variant == "raw" else 256, width)
        if graph:
            self.node = nn.Linear(18, 32)
            self.message = nn.Sequential(nn.Linear(64, width), nn.ReLU())
        if attention:
            self.attn = nn.MultiheadAttention(
                width, 4, dropout=dropout, batch_first=True
            )
            self.norm = nn.LayerNorm(width)
        self.blocks = (
            nn.ModuleList(Block(2**i, width, dropout) for i in range(depth))
            if variant not in ["cnn", "lstm"]
            else nn.ModuleList()
        )
        if variant == "lstm":
            self.lstm = nn.LSTM(width, width, batch_first=True)
        self.head = nn.Linear(width + n + 12 * geometry, 10)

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
                    self.roles,
                )
            )
            z = a.new_zeros(b, t, self.width)
            z[m] = self.proj(torch.cat([x.mean((2, 3)), x.amax((2, 3))], 1)).float()
        if hasattr(self, "node"):
            p = a[m]
            labels = F.pad(r.long(), (0, 1), value=10)
            role = F.one_hot(labels, 11).float()[:, None].expand(-1, t, -1, -1)[m]
            nodes = F.relu(self.node(torch.cat([p / 10, role], -1)))
            dist = (p[:, :, None, :2] - p[:, None, :, :2]).square().sum(-1)
            edges = (-dist / 32 - 1e4 * torch.eye(23, device=a.device)).softmax(-1)
            z[m] = z[m] + self.message(torch.cat([nodes, edges @ nodes], -1)).mean(1)
        z = z * m[..., None]
        x = z
        if v == "lstm":
            x = self.lstm(x)[0]
        for block in self.blocks:
            x = block(x, m[..., None])
        if hasattr(self, "attn"):
            # Padded query rows attend only to themselves, avoiding all-masked softmax.
            eye = torch.eye(t, device=a.device, dtype=torch.bool)
            allowed = (m[:, None, :] & torch.ones_like(eye).tril()) | eye
            update = self.attn(
                x,
                x,
                x,
                attn_mask=(~allowed).repeat_interleave(4, 0),
                need_weights=False,
            )[0]
            x = self.norm(x + update) * m[..., None]
        parts = [x, ctx[:, None].expand(-1, t, -1)]
        if self.geometry:
            parts.append(football(a, r))
        y = self.head(torch.cat(parts, 2)).float()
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


def football(a, r):
    off, de = a[:, :, :11, :4], a[:, :, 11:22, :4]
    qb = r[:, :11] == 0
    q = torch.where(
        qb.any(1)[:, None, None], (off * qb[:, None, :, None]).sum(2), a[:, :, 22, :4]
    )
    delta = de - q[:, :, None]
    xy = delta[..., :2]
    dist = xy.square().sum(-1).clamp_min(0.01).sqrt()
    closing = -(xy * delta[..., 2:]).sum(-1) / dist
    gaps = (
        (off[:, :, :, None, :2] - de[:, :, None, :, :2])
        .square()
        .sum(-1)
        .amin(-1)
        .sqrt()
    )
    rec = ((r[:, :11] >= 1) & (r[:, :11] <= 3))[:, None]
    count = rec.sum(-1).clamp_min(1)

    def nearest(side):
        return dist.masked_fill(~side, 20).amin(-1).clamp_max(20)

    return torch.stack(
        [
            q[..., 0] / 10,
            q[..., 1].abs() / 27,
            dist.amin(-1) / 10,
            (dist < 3).float().sum(-1) / 3,
            closing.masked_fill(dist > 6, 0).amax(-1) / 10,
            nearest(xy[..., 0] >= 0) / 10,
            nearest(xy[..., 1] >= 0) / 10,
            nearest(xy[..., 1] < 0) / 10,
            (gaps * rec).amax(-1) / 10,
            (gaps * rec).sum(-1) / count / 10,
            ((gaps > 2) & rec).float().sum(-1) / count,
            ((dist < 5) & (closing > 1)).float().sum(-1) / 4,
        ],
        -1,
    )


def early_weights(t):
    return (t >= 15) * (
        0.5
        + 0.5 * (t <= 45).float()
        + 0.5 * (t <= 35).float()
        + 0.5 * (t <= 25).float()
    )


def loss(out, m, y, c, early=False, completion=1.0, yards=1.0):
    logit, mu, s, lw = out
    t = torch.arange(m.shape[1], device=m.device)
    last = (m * t).amax(1, keepdim=True)
    w = m * (t >= 15) * (1 + (t - 15) / 80 + 2 * (t == last))
    if early:
        w = m * early_weights(t)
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
    return ((yards * nll + completion * bce) * w).sum() / w.sum().clamp_min(1)


def mirror(a):
    a = a.clone()
    a[..., [1, 3, 6]] *= -1
    return a
