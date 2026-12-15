"""按时间训练两套不看赔率的模型，保留历史时点的样本外判断。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from context_form import context_features
from dataset import DIR, HISTORY
from model import apply_fit, label
from threadpoolctl import threadpool_limits
from train import FOLDS, TEST, fit_tree, histories, metrics, sha


def context_table(hist, folder):
    path = folder / "extra_features.npz"
    key = sha(HISTORY) + sha(DIR / "context_form.py")
    if path.exists():
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) == key:
                return f["values"]
    xx = context_features(hist, hist)
    assert np.isfinite(xx).all()
    np.savez(path, values=xx, key=key)
    return xx


def build(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    history, base = histories(folder / "final_features.npz")
    context = context_table(history, folder)
    features = np.column_stack([base, context]).astype("float32")
    y = np.asarray([label(r) for r in history])
    dates = np.asarray([r["at"][:10] for r in history])
    del history, context
    scores = {}
    cache = folder / "ratings.npz"
    key = (
        sha(HISTORY)
        + sha(DIR / "model.py")
        + sha(DIR / "context_form.py")
        + sha(DIR / "ratings.py")
        + sha(DIR / "train.py")
    )
    if cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if str(f["key"]) == key:
                return
    stages = ("2024-08-01", "2025-03-01", *FOLDS)
    # 先做历史时点的滚动预测。所有跨到下个时段的预测都使用固定参数。
    preds = np.zeros((2, len(y), 3))
    base_n = base.shape[1]
    for start, end in zip(stages, stages[1:] + ("9999",)):
        tr = dates < start
        val = (dates >= start) & (dates < end)
        for i, x in enumerate((base, features)):
            model = fit_tree(x[tr], y[tr], "form")
            preds[i, val] = apply_fit(model, x[val])
        scores[start] = [metrics(y[val], v[val]) for v in preds]
        print(
            start,
            tr.sum(),
            val.sum(),
            [(round(v["accuracy"], 5), round(v["logloss"], 5)) for v in scores[start]],
            flush=True,
        )
    valid = (dates >= FOLDS[0]) & (dates < TEST)
    candidates = {
        str(w): metrics(y[valid], (1 - w) * preds[0, valid] + w * preds[1, valid]) for w in [0.0, 0.5, 1.0]
    }
    best = max(candidates, key=lambda k: (candidates[k]["accuracy"], -candidates[k]["logloss"]))
    weight = float(best)
    all_scores = (1 - weight) * preds[0] + weight * preds[1]
    test = dates >= TEST
    report = {
        "scores": scores,
        "selection": candidates,
        "weight": weight,
        "test": metrics(y[test], all_scores[test]),
        "original": metrics(y[test], preds[0, test]),
    }
    print(
        "form validation", best, [(k, v["accuracy"], v["logloss"]) for k, v in candidates.items()], flush=True
    )
    specs = {"weight": weight, "base_n": base_n}
    if weight < 1:
        specs["base"] = fit_tree(base, y, "form")
    if weight > 0:
        specs["extra"] = fit_tree(features, y, "form")
    (folder / "ratings.json").write_text(json.dumps({"spec": specs, "report": report}))
    np.savez(cache, key=key, oof=all_scores, old=preds[0])
    print("ready", len(y), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    with threadpool_limits(limits=1):
        build(p.parse_args().cache)
