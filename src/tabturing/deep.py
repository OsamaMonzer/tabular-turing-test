"""The three neural generators: G3 (TVAE), G6 (tabular diffusion) and G8 (CTGAN).

Optional: ``pip install -e .[deep]``. TVAE and CTGAN come from the ``ctgan`` package. The
diffusion model is a small TabDDPM-style network written here, simpler than the synthcity one
used in the competition.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from numpy.random import Generator
from sklearn.preprocessing import QuantileTransformer

from .table import Table


def _frame(real: Table) -> tuple[pd.DataFrame, list[str]]:
    num = {f"n{j}": real.X[:, j] for j in range(real.X.shape[1])}
    cat = {f"c{j}": real.C[:, j].astype(str) for j in range(real.C.shape[1])}
    return pd.DataFrame({**num, **cat}), list(cat)


def _ctgan_family(kind: str, real: Table, n: int, rng: Generator, epochs: int) -> Table:
    import ctgan
    import torch

    seed = int(rng.integers(2**31))
    torch.manual_seed(seed)
    np.random.seed(seed % 2**32)
    frame, cat = _frame(real)
    batch = min(500, max(10, len(real) // 20 * 10))
    options = {"epochs": epochs, "batch_size": batch, "enable_gpu": torch.cuda.is_available()}
    model = getattr(ctgan, kind)(**options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(frame, cat)
        fake = model.sample(3 * n)
    X = fake[[c for c in frame if c not in cat]].to_numpy(float)
    C = fake[cat].to_numpy().astype(int) if cat else np.zeros((len(fake), 0), int)
    # Like the host's rows, copies never leave the real range.
    inside = ((X >= real.X.min(0)) & (X <= real.X.max(0))).all(1) if X.shape[1] else np.ones(len(X), bool)
    keep = np.r_[np.flatnonzero(inside), np.flatnonzero(~inside)][:n]
    return Table(np.clip(X[keep], real.X.min(0), real.X.max(0)) if X.shape[1] else X[keep], C[keep])


def g3_tvae(real: Table, n: int, rng: Generator, epochs: int = 200) -> Table:
    """G3: variational autoencoder for tables (Xu et al., 2019)."""
    return _ctgan_family("TVAE", real, n, rng, epochs)


def g8_ctgan(real: Table, n: int, rng: Generator, epochs: int = 60) -> Table:
    """G8: conditional GAN for tables (Xu et al., 2019), trained briefly.

    The host's G8 keeps the shape of single columns but loses most links between them.
    """
    return _ctgan_family("CTGAN", real, n, rng, epochs)


def g6_diffusion(
    real: Table, n: int, rng: Generator, steps: int = 100, iterations: int = 2500, width: int = 256
) -> Table:
    """G6: denoising diffusion in the style of TabDDPM (Kotelnikov et al., 2023).

    Numbers are mapped to normal scores, categories to scaled one-hot blocks. A small network
    learns to remove noise; sampling runs the chain backwards.
    """
    import torch
    from torch import nn

    seed = int(rng.integers(2**31))
    torch.manual_seed(seed)
    d = real.X.shape[1]
    blocks = []
    if d:
        to_normal = QuantileTransformer(
            n_quantiles=min(1000, len(real)), output_distribution="normal", random_state=0
        ).fit(real.X)
        blocks.append(np.clip(to_normal.transform(real.X), -4, 4))
    sizes = [int(real.C[:, j].max()) + 1 for j in range(real.C.shape[1])]
    blocks += [2.0 * np.eye(s)[real.C[:, j]] - 1.0 for j, s in enumerate(sizes)]
    data = torch.tensor(np.column_stack(blocks), dtype=torch.float32)
    t = torch.arange(steps + 1) / steps
    alpha_bar = torch.cos((t + 0.008) / 1.008 * torch.pi / 2) ** 2
    alpha_bar = (alpha_bar / alpha_bar[0]).clamp(1e-5, 1)
    beta = (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)

    freq = torch.exp(-torch.arange(16) * np.log(1000.0) / 16)

    def embed(step: torch.Tensor) -> torch.Tensor:
        angle = step[:, None].float() * freq[None]
        return torch.cat([angle.sin(), angle.cos()], 1)

    p = data.shape[1]
    net = nn.Sequential(
        nn.Linear(p + 32, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, p),
    )  # fmt: skip
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iterations)
    for _ in range(iterations):
        x0 = data[torch.randint(len(data), (256,))]
        s = torch.randint(1, steps + 1, (256,))
        eps = torch.randn_like(x0)
        xt = alpha_bar[s].sqrt()[:, None] * x0 + (1 - alpha_bar[s]).sqrt()[:, None] * eps
        loss = ((net(torch.cat([xt, embed(s)], 1)) - eps) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        decay.step()
    with torch.no_grad():
        x = torch.randn(n, p)
        for s in range(steps, 0, -1):
            b, ab = beta[s - 1], alpha_bar[s]
            eps = net(torch.cat([x, embed(torch.full((n,), s))], 1))
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-4, 4)
            prev = alpha_bar[s - 1]
            x = prev.sqrt() * b / (1 - ab) * x0 + (1 - b).sqrt() * (1 - prev) / (1 - ab) * x
            if s > 1:
                x = x + (b * (1 - prev) / (1 - ab)).sqrt() * torch.randn_like(x)
    fake = x.numpy().astype(float)
    X = to_normal.inverse_transform(fake[:, :d]) if d else np.zeros((n, 0))
    codes, at = [], d
    for s in sizes:
        codes.append(fake[:, at : at + s].argmax(1))
        at += s
    return Table(X, np.column_stack(codes) if codes else np.zeros((n, 0), int))


DEEP_GENERATORS = {"G3": g3_tvae, "G6": g6_diffusion, "G8": g8_ctgan}
