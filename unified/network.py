"""Portable PyTorch computation on frozen Chemprop 2.2.1 MolGraphs, tested against nn."""

import copy
import math
import random

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn


class Packed:
    """Concatenate selected molecules without padding; local edges stay within each graph."""

    def __init__(self, path, device):
        self.device = device
        with np.load(path, allow_pickle=False) as z:
            if str(z["chemprop"]) != "2.2.1" or str(z["rdkit"]) != "2023.09.6":
                raise ValueError("Unexpected graph features")
            self.vp, self.ep = z["vp"], z["ep"]
            self.V = torch.as_tensor(z["V"], device=device)
            self.E = torch.as_tensor(z["E"], device=device)
            self.edge = torch.as_tensor(z["edge"], device=device, dtype=torch.long)

    def __call__(self, ids):
        def ranges(ptr):
            lens = ptr[ids + 1] - ptr[ids]
            end = np.cumsum(lens)
            starts = end - lens
            return np.arange(end[-1]) + np.repeat(ptr[ids] - starts, lens), lens, starts

        vi, nv, starts = ranges(self.vp)
        ei, ne, _ = ranges(self.ep)
        tensor = lambda x: torch.as_tensor(x, device=self.device, dtype=torch.long)
        ei = tensor(ei)
        return (
            self.V[tensor(vi)],
            self.E[ei],
            self.edge[:, ei] + tensor(np.repeat(starts, ne)),
            tensor(np.arange(len(ei)) ^ 1),
            tensor(np.repeat(np.arange(len(ids)), nv)),
            len(ids),
        )


def graph_store(path, device):
    return Packed(path, device)


def summed(x, groups, n):
    return x.new_zeros((n, x.shape[1])).index_add_(0, groups, x)


class DMPNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_i = nn.Linear(86, 300, bias=False)
        self.W_h = nn.Linear(300, 300, bias=False)
        self.W_o = nn.Linear(372, 300)
        self.head = nn.Sequential(nn.Linear(300, 300), nn.ReLU(), nn.Linear(300, 1))

    def encode(self, graph):
        v, e, (src, dst), rev, batch, n = graph
        h0 = self.W_i(torch.cat([v[src], e], 1))
        h = h0.relu()
        for _ in range(2):
            m = summed(h, dst, len(v))[src] - h[rev]
            h = (h0 + self.W_h(m)).relu()
        a = self.W_o(torch.cat([v, summed(h, dst, len(v))], 1)).relu()
        return summed(a, batch, n) / 100

    def forward(self, graph):
        return self.head(self.encode(graph)).squeeze(-1)


def train_gnn(data, y, train, val, test, seed, cls, epochs, batch, device):
    if epochs < 1 or batch < 1:
        raise ValueError("invalid training plan")
    random.seed(seed)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = DMPNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss = nn.BCEWithLogitsLoss() if cls else nn.MSELoss()
    mu, sigma = (0.0, 1.0) if cls else (float(y[train].mean()), float(y[train].std()))
    if sigma <= 0:
        raise ValueError("invalid regression scale")
    target = torch.as_tensor((y - mu) / sigma, dtype=torch.float32, device=device)

    def chunks(ids):
        for a in range(0, len(ids), batch):
            yield ids[a : a + batch]

    @torch.no_grad()
    def predict(ids):
        model.eval()
        yhat = torch.cat([model(data(i)) for i in chunks(ids)])
        p = (yhat.sigmoid() if cls else yhat * sigma + mu).cpu().numpy()
        if not np.isfinite(p).all():
            raise ValueError("nonfinite network output")
        return p

    nstep = math.ceil(len(train) / batch)
    warm = min(2 * nstep, epochs * nstep)
    best = -np.inf
    history = []
    for epoch in range(epochs):
        model.train()
        for j, idx in enumerate(chunks(rng.permutation(train))):
            step = epoch * nstep + j + 1
            lr = (
                0.0001 + 0.0009 * step / warm
                if step <= warm
                else 0.001 * 0.1 ** ((step - warm) / (epochs * nstep - warm))
            )
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            L = loss(model(data(idx)), target[idx])
            L.backward()
            opt.step()
        pred = predict(val)
        score = (
            average_precision_score(y[val], pred)
            if cls
            else -np.sqrt(np.mean((pred - y[val]) ** 2))
        )
        history.append(float(score))
        if score > best:
            best = score
            state = copy.deepcopy(model.state_dict())
            selected = epoch + 1
    model.load_state_dict(state)
    return predict(test), {
        "best_epoch": selected,
        "validation_scores": history,
        "selected_by": "AP" if cls else "negative_RMSE",
        "train_label_mean": mu,
        "train_label_sd": sigma,
        "torch": str(torch.__version__),
        "device": str(device),
        "chemprop_features": "2.2.1",
        "backend": "torch-dmpnn",
        "parameters": sum(p.numel() for p in model.parameters()),
    }
