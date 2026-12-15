"""训练 3.0，先用较早比赛锁定模型和双选条件，再在后续比赛上计分。"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from context_form import NAMES
from dataset import DIR, HISTORY, MARKET, read
from decisions import audit_choices, rank
from draw_model import fit_draw
from model import H_NAMES, label, market_input
from more_odds import stage
from ratings import build, context_table
from signals import (
    adequate,
    anchor_prediction,
    build_inputs,
    can_blend,
    rank_inputs,
    views,
    with_anchor,
)
from threadpoolctl import threadpool_limits
from titan import ZONE
from train import (
    FOLDS,
    TEST,
    combine,
    fit,
    fit_tree,
    histories,
    metrics,
    sha,
)

VERSION = "3.1"
POLICIES = [
    {"minimum": b, "gap": gap, "separation": sep}
    for b, gap, sep in [
        (0.295, 0.125, 0.005),
        (0.30, 0.15, 0.01),
        (0.305, 0.17, 0.015),
        (0.32, 0.14, 0.02),
        (0.33, 0.12, 0.02),
        (0.34, 0.12, 0.025),
        (0.335, 0.10, 0.04),
        (0.35, 0.10, 0.03),
    ]
]


def take(d, ids):
    return {k: v[ids] for k, v in d.items()}


def fit_legacy(d, y):
    base = fit(d["old"], y, 0.6 * len(y), d["offset"])
    draw = fit_draw(d["aux"], d["raw"], (y == 1).astype(float))
    return {"old": base, "draw": draw}


def fit_new(d, y):
    n = len(y)
    order, x, first, second = rank_inputs(d)
    left = y != order[:, 0]
    return {
        "favorite": fit_draw(x, first, (~left).astype(float)),
        "runner": fit_draw(
            x[left], second[left], (y[left] == order[left, 1]).astype(float)
        ),
        **fit_legacy(d, y),
        "n": n,
        "noeu": fit(d["shape"], y, n * 0.35, d["ahprior"]),
        "side": fit(d["side"], y, n * 0.5, d["prior"]),
        "full": fit(d["full"], y, n * 1.25, d["offset"]),
        "tree": fit_tree(d["full"], y, "residual", np.ascontiguousarray(d["prior"])),
    }


def favorite(d):
    av = d["price"]
    choices = np.argmin(av, axis=1)
    choices[(np.isclose(av, av.min(1)[:, None], atol=1e-10, rtol=0)).sum(1) > 1] = -1
    return choices


def change(y, p, f):
    pred = p.argmax(1)
    changed = (pred != f) & (f >= 0)
    corrected = changed & (pred == y)
    lost = changed & (f == y)
    return {
        "changed": int(changed.sum()),
        "corrected": int(corrected.sum()),
        "lost": int(lost.sum()),
        "neither": int((changed & ~corrected & ~lost).sum()),
        "net": int(corrected.sum() - lost.sum()),
        "hits": int((pred == y).sum()),
        "tied": int((f < 0).sum()),
        "low_hits": int((f == y).sum()),
        "missed_favorite": int(((f >= 0) & (f != y)).sum()),
    }


def pair_stats(rows, y, p, rule, market):
    mask, control = audit_choices(rows, p, rule, market)
    top = rank(p)
    bk = rank(market)
    hit = top[:, 0] == y
    rescue = (top[:, 1] == y) & mask
    coverage = hit | rescue
    bench = (bk[:, 0] == y) | ((bk[:, 1] == y) & control)
    same = (bk[:, 0] == y) | ((bk[:, 1] == y) & mask)
    info = {
        "n": len(y),
        "double": int(mask.sum()),
        "single_hits": int((hit & ~mask).sum()),
        "double_hits": int((mask & coverage).sum()),
        "top1_hits": int(hit.sum()),
        "extra": int(rescue.sum()),
        "coverage": int(coverage.sum()),
        "control": int(bench.sum()),
        "same_rows": int(same.sum()),
        "control_count": int(control.sum()),
        "control_at_one": int((bk[:, 0] == y).sum()),
        "rescued_draws": int((rescue & (y == 1)).sum()),
    }
    return info, mask, control, coverage, bench


def crossval(rows, data, y):
    dates = np.array([r["at"][:10] for r in rows])
    legacy = np.array([stage(r) == "v2" for r in rows])
    valid = np.array([adequate(r) for r in rows])
    ids = []
    parts = {}
    fold_report = []
    for a, b in itertools.pairwise(FOLDS):
        train = dates < a
        val = (dates >= a) & (dates < b) & valid
        inputs = take(data, val)
        new = fit_new(take(data, train), y[train])
        old = fit_legacy(take(data, train & legacy), y[train & legacy])
        pred = views(new, inputs)
        pred = with_anchor(pred, anchor_prediction(old, inputs))
        fold_report.append(
            {
                "start": a,
                "stop": b,
                "n": int(val.sum()),
                "train": int(train.sum()),
                "hits": {
                    k: int((v.argmax(1) == y[val]).sum()) for k, v in pred.items()
                },
            }
        )
        for k, v in pred.items():
            parts.setdefault(k, []).append(v)
        ids.extend(np.flatnonzero(val))
    target = y[ids]
    prices = take(data, ids)
    f = favorite(prices)
    validrows = [rows[i] for i in ids]
    predictions = {k: np.vstack(v) for k, v in parts.items()}
    scores = {
        k: {**metrics(target, p), **change(target, p, f)}
        for k, p in predictions.items()
    }
    for name, s in scores.items():
        print(
            "dev",
            name,
            s["hits"],
            s["changed"],
            s["corrected"],
            s["lost"],
            round(s["accuracy"], 5),
            round(s["logloss"], 5),
            flush=True,
        )
    # 首要目标为单项命中数。避免以大幅损伤概率质量为代价，在同分时优先纠正更多热门误判。
    candidates = [
        k
        for k in scores
        if k not in ("eu", "form")
        and scores[k]["logloss"]
        <= max(scores["eu"]["logloss"], scores["v2"]["logloss"]) + 0.002
    ]
    if not candidates:
        candidates = ["retrained"]
    winner = max(
        candidates,
        key=lambda k: (
            scores[k]["hits"],
            scores[k]["corrected"],
            -scores[k]["logloss"],
        ),
    )
    p = predictions[winner]
    pairs = []
    for policy in POLICIES:
        result = pair_stats(validrows, target, p, policy, prices["eu"])[0]
        pairs.append(dict(rule=policy, **result))
    allowed = [r for r in pairs if r["double"] <= 0.25 * r["n"]]
    # 在每批上限与逐场门槛内优先补中首选失误，同时核对同名额的欧赔对照。
    chosen = max(
        allowed or pairs,
        key=lambda r: (r["extra"], r["coverage"] - r["control"], -r["double"]),
    )
    print("lock", winner, chosen, flush=True)
    return {
        "winner": winner,
        "rule": chosen["rule"],
        "models": scores,
        "folds": fold_report,
        "dual_rules": pairs,
    }


def input_data(folder, dev_only):
    hist, base = histories(folder / "final_features.npz")
    ctx = context_table(hist, folder)
    ratings = json.loads((folder / "ratings.json").read_text())
    rows = [r for r in read(MARKET) if not dev_only or r["at"] < TEST]
    wanted = {r["sid"] for r in rows}
    indices = {v["sid"]: i for i, v in enumerate(hist) if v["sid"] in wanted}
    ids = np.array([indices[r["sid"]] for r in rows])
    if len(set(ids)) != len(rows) or not all(
        hist[i]["at"] == r["at"] for i, r in zip(ids, rows)
    ):
        raise ValueError("样本时刻或编号不一致")
    del hist
    with np.load(folder / "ratings.npz", allow_pickle=False) as f:
        form = f["oof"][ids]
        oldform = f["old"][ids]
    assert np.allclose(form.sum(1), 1)
    return rows, base[ids], ctx[ids], form, oldform, ratings


def backup_models(rows, base):
    out = {}
    for kind in ("eu", "ah"):
        ids = [i for i, r in enumerate(rows) if r[kind]]
        rs = [rows[i] for i in ids]
        x, off = market_input(kind, rs, base[ids])
        y = np.array([label(r) for r in rs])
        if kind == "eu":
            out[kind] = fit(x, y, 0.6 * len(y), off)
        else:
            out[kind] = combine(fit(x, y, 100.0), fit_tree(x, y, "ah"), 0.25)
    return out


def train(folder, dev_only=False):
    folder = Path(folder)
    build(folder)
    allrows, h, c, f, oldform, ratings = input_data(folder, dev_only)
    idx = np.array([i for i, r in enumerate(allrows) if can_blend(r)])
    rows = [allrows[i] for i in idx]
    d = build_inputs(rows, h[idx], c[idx], f[idx])
    y = np.array([label(r) for r in rows])
    before = np.array([r["at"] < TEST for r in rows])
    devrows = [r for r in rows if r["at"] < TEST]
    dev = crossval(devrows, take(d, before), y[before])
    lock = folder / "v3_locked.json"
    if dev_only:
        lock.write_text(json.dumps(dev, ensure_ascii=False, indent=2))
        return
    if lock.exists():
        initial = json.loads(lock.read_text())
        if (
            initial["winner"] != dev["winner"]
            or initial["rule"] != dev["rule"]
            or initial["folds"] != dev["folds"]
        ):
            raise ValueError("追加数据改变了验证集或锁定参数，请先核查")
    mask = np.array([r["at"] >= TEST and adequate(r) for r in rows])
    old_idx = np.array([stage(r) == "v2" for r in rows])
    testrows = [r for r, b in zip(rows, mask) if b]
    inp = take(d, mask)
    held = views(fit_new(take(d, before), y[before]), inp)
    held = with_anchor(
        held,
        anchor_prediction(
            fit_legacy(take(d, before & old_idx), y[before & old_idx]), inp
        ),
    )
    held["v2_form"] = oldform[idx][mask]
    held["model"] = held[dev["winner"]]
    from review import summarize

    report = summarize(testrows, y[mask], held, inp, dev, allrows, ratings["report"])
    final = fit_new(d, y)
    meta = {
        "time": datetime.now(ZONE).isoformat(timespec="seconds"),
        "version": VERSION,
        "cutoff": allrows[-1]["at"],
        "last_page": json.loads((DIR / "data/history.json").read_text())["last_page"],
        "model": dev["winner"],
        "form_features": [*H_NAMES, *NAMES],
        "sha256": {
            s.name: sha(s) for s in [HISTORY, MARKET] + sorted(DIR.glob("*.py"))
        },
    }
    spec = {
        "meta": meta,
        "form": ratings["spec"],
        "anchor": fit_legacy(take(d, old_idx), y[old_idx]),
        "both": final,
        "policy": {
            **dev["rule"],
            "draw": json.loads((DIR / "平局专项" / "决策参数.json").read_text())[
                "policy"
            ],
        },
        **backup_models(allrows, h),
    }
    meta["decision_sha256"] = {
        s.name: sha(s)
        for s in (DIR / "平局专项" / "决策参数.json", DIR / "平局专项" / "policy.py")
    }
    report.update(
        meta=meta,
        development=dev,
        decision_rule=spec["policy"]["draw"],
        base_evaluation_version="3.0",
    )
    for name, obj in [("model", spec), ("metrics", report)]:
        tmp = DIR / (name + ".tmp")
        tmp.write_text(
            json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
        )
        tmp.replace(DIR / (name + ".json"))
    print("trained", len(allrows), len(rows), meta["time"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir", type=Path, default=DIR.parent.parent / "work" / "train3"
    )
    ap.add_argument("--dev-only", action="store_true")
    args = ap.parse_args()
    with threadpool_limits(limits=1):
        train(args.cache_dir, args.dev_only)


if __name__ == "__main__":
    main()
