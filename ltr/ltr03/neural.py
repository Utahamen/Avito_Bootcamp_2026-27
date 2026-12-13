"""Compact CUDA MLP, with frozen train-only preprocessing and complete-query batches."""

import time
from itertools import accumulate

import numpy as np
import polars as pl
import torch
from torch import nn

from ltr.screen_models import CAT, group_sizes

from .losses import pairs, ranking_loss


class Preprocess:
    def __init__(self, train, columns):
        if set(columns) & {"search_id", "item_id", "target", "day"} or len(set(columns)) != len(
            columns
        ):
            raise ValueError("Invalid input feature list")
        self.numeric = [c for c in columns if c not in CAT]
        self.categories = [c for c in columns if c in CAT]
        self.vocab = {c: train[c].drop_nulls().unique().sort().to_list() for c in self.categories}
        values = train.select(
            pl.when(pl.col(c).is_finite()).then(pl.col(c).cast(pl.Float64)).alias(c)
            for c in self.numeric
        )
        means = values.mean().row(0)
        stds = values.std(ddof=0).row(0)
        self.mean = np.array([x if x is not None else 0 for x in means], dtype=np.float64)
        self.scale = np.array([x if x and np.isfinite(x) else 1 for x in stds], dtype=np.float64)

    def transform(self, frame):
        raw = frame.select(self.numeric).to_numpy().astype(np.float32, copy=False)
        valid = np.isfinite(raw)
        output = np.zeros((len(raw), 2 * len(self.numeric)), dtype=np.float32)
        width = len(self.numeric)
        normalized = (np.where(valid, raw, self.mean) - self.mean) / self.scale
        output[:, :width] = np.clip(normalized, -16, 16)
        output[:, width:] = ~valid
        values = np.zeros((len(raw), len(self.categories)), dtype=np.int64)
        for i, col in enumerate(self.categories):
            values[:, i] = (
                frame[col]
                .replace_strict(
                    self.vocab[col],
                    range(1, len(self.vocab[col]) + 1),
                    default=0,
                    return_dtype=pl.Int64,
                )
                .fill_null(0)
                .to_numpy()
            )
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite transformed values")
        return output, values


class Scorer(nn.Module):
    def __init__(self, pre):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(
                len(pre.vocab[col]) + 1,
                min(32, max(4, round((len(pre.vocab[col]) + 1) ** 0.25) * 4)),
                padding_idx=0,
            )
            for col in pre.categories
        )
        width = 2 * len(pre.numeric) + sum(e.embedding_dim for e in self.embeddings)
        self.layers = nn.Sequential(
            nn.Linear(width, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, num, cat):
        features = [num, *(layer(cat[:, i]) for i, layer in enumerate(self.embeddings))]
        return self.layers(torch.cat(features, dim=1)).squeeze(-1)


def device():
    if not torch.cuda.is_available():
        raise RuntimeError("EXP-LTR-03 requires CUDA PyTorch. See LTR-03.md")
    return torch.device("cuda:0")


def query_batches(sizes, order, rows, searches):
    group = []
    count = 0
    for i in order:
        size = sizes[i]
        if group and (count + size > rows or len(group) == searches):
            yield group
            group, count = [], 0
        group.append(i)
        count += size
    if group:
        yield group


def train(frame, columns, name, params, seed):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gpu = device()
    started = time.perf_counter()
    pre = Preprocess(frame, columns)
    prep_seconds = time.perf_counter() - started
    model = Scorer(pre).to(gpu)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"])
    sizes = group_sizes(frame).astype(np.int64, copy=False)
    queries = frame["search_id"].to_numpy()
    if not len(queries) or np.count_nonzero(queries[1:] != queries[:-1]) + 1 != len(sizes):
        raise ValueError("Training queries must be contiguous")
    starts = list(accumulate(sizes, initial=0))
    labels = frame["target"].to_numpy()
    features = frame.select(columns)
    if not np.isin(labels, (0, 1, 3)).all():
        raise ValueError("Unexpected ranking targets")
    torch.cuda.reset_peak_memory_stats(gpu)
    curve = []
    started = time.perf_counter()
    for _ in range(params["epochs"]):
        num_batches, total = 0, torch.zeros((), device=gpu)
        for groups in query_batches(
            sizes, rng.permutation(len(sizes)), params["batch_rows"], params["batch_searches"]
        ):
            indices = np.concatenate([np.arange(starts[g], starts[g + 1]) for g in groups])
            lengths = sizes[groups]
            group = np.repeat(np.arange(len(groups)), lengths)
            position = np.concatenate([np.arange(n) for n in lengths])
            shape = (len(groups), int(lengths.max()))
            padded = np.zeros(shape, dtype=np.float32)
            padded[group, position] = labels[indices]
            edge, owners = (
                (None, None)
                if name == "listnet"
                else pairs(padded, lengths, params["max_pairs"], rng)
            )
            eligible = (padded > 0).any() if name == "listnet" else bool(len(owners))
            if not eligible:
                continue
            num, cat = pre.transform(features[indices.tolist()])
            num, cat = (torch.from_numpy(a).to(gpu) for a in (num, cat))
            g, p = (
                torch.from_numpy(np.asarray(a, dtype=np.int64)).to(gpu) for a in (group, position)
            )
            target = torch.from_numpy(padded).to(gpu)
            mask = (
                torch.arange(shape[1], device=gpu) < torch.as_tensor(lengths, device=gpu)[:, None]
            )
            scores = torch.zeros(shape, device=gpu).index_put((g, p), model(num, cat))
            optimizer.zero_grad(set_to_none=True)
            loss = ranking_loss(
                name,
                scores,
                target,
                mask,
                None if edge is None else torch.from_numpy(edge).to(gpu),
                None if owners is None else torch.from_numpy(owners).to(gpu),
            )
            loss.backward()
            optimizer.step()
            total += loss.detach()
            num_batches += 1
        if not num_batches:
            raise ValueError("No queries have eligible training targets")
        value = float(total.item() / num_batches)
        if not np.isfinite(value):
            raise ValueError("Nonfinite neural training loss")
        curve.append(value)
    fit_seconds = time.perf_counter() - started
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    return {"preprocessing": pre, "weights": state}, {
        "fit_seconds": fit_seconds,
        "preprocess_seconds": prep_seconds,
        "training_loss": curve,
        "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(gpu),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "task_type": "GPU",
    }


def predict(checkpoint, frame, batch_rows=16384):
    gpu = device()
    pre = checkpoint["preprocessing"]
    model = Scorer(pre).to(gpu)
    model.load_state_dict(checkpoint["weights"])
    model.eval()
    out = []
    with torch.inference_mode():
        for batch in frame.iter_slices(batch_rows):
            num, cat = pre.transform(batch)
            values = model(torch.from_numpy(num).to(gpu), torch.from_numpy(cat).to(gpu))
            out.append(values.cpu().numpy())
    result = np.concatenate(out)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite neural scores")
    return result
