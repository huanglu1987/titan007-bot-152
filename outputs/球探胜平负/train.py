"""时间外验证后全量重训。模型参数为 JSON，在线无需反序列化外部代码。"""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
from collections import Counter
from datetime import datetime

import numpy as np
from collect_odds import chosen
from dataset import DATA, DIR, HISTORY, MARKET, csv_safe, read
from draw_model import draw_features, fit_draw
from model import (
    H_NAMES,
    LABELS,
    apply_fit,
    history_features,
    implied,
    label,
    market_input,
    mode,
    predict_models,
)
from scipy.optimize import minimize
from scipy.special import logsumexp
from titan import ASIAN, EU, ZONE

VAL = "2025-08-01"
TEST = "2026-10-01"
FOLDS = (VAL, "2026-01-01", "2026-05-01", TEST)
MODELPATH = DIR / "model.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(x, y, penalty, offset=None):
    """带固定初盘先验和 L2 收缩的三分类逻辑回归。"""
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    z = np.clip((x - mean) / scale, -5, 5)
    z = np.column_stack([z, np.ones(len(x))])
    truth = np.eye(3)[y]
    shrink = np.ones((z.shape[1], 1)) * penalty
    shrink[-1] = 0.12 * penalty if offset is not None else 0

    def fun(w):
        w = w.reshape(-1, 3)
        logits = z @ w
        if offset is not None:
            logits += offset
        logp = logits - logsumexp(logits, axis=1, keepdims=True)
        loss = -(logp * truth).sum() + 0.5 * (shrink * w * w).sum()
        grad = z.T @ (np.exp(logp) - truth) + shrink * w
        return loss / len(x), grad.ravel() / len(x)

    res = minimize(
        fun,
        np.zeros(3 * z.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"gtol": 1e-7, "ftol": 1e-11, "maxiter": 240},
    )
    if not res.success:
        raise RuntimeError(str(res.message))
    w = res.x.reshape(-1, 3)
    return {
        "n": len(y),
        "penalty": penalty,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coef": w[:-1].tolist(),
        "bias": w[-1].tolist(),
    }


def logloss(y, p):
    return -np.log(np.maximum(p[np.arange(len(p)), y], 1.0e-14))


def compact_fit(x, y, offset, kind):
    """只校准少量稳定信号，减少稀疏公司和强相关指标的干扰。"""
    # 强弱差、平局定价、Pinnacle 和 Bet365 相对均值的差异、早晚首报差异。
    cols = [0, 1, 2, 7, 8, 11, 12, 17, 18]
    if kind == "both":
        # 初始总进球、让球与欧赔方向偏差。
        cols.extend([21, 31])
    # 最后的十二个位置是战绩特征，保留联赛平局率及长期评级差。
    cols.extend([-8, -3])
    model = fit(x[:, cols], y, len(y) * 0.25, offset)
    for key, default, shape in (
        ("coef", 0, (x.shape[1], 3)),
        ("mean", 0, x.shape[1]),
        ("scale", 1, x.shape[1]),
    ):
        values = np.full(shape, default, dtype=float)
        values[cols] = model[key]
        model[key] = values.tolist()
    return model


def metrics(y, p):
    if len(y) == 0:
        return {}
    pred = np.argmax(p, axis=1)
    return {
        "n": len(y),
        "accuracy": float(np.mean(pred == y)),
        "logloss": float(logloss(y, p).mean()),
        "brier": float(((p - np.eye(3)[y]) ** 2).sum(axis=1).mean()),
        "mean_probs": p.mean(axis=0).tolist(),
        "observed": np.eye(3)[y].mean(axis=0).tolist(),
        "confusion": (np.eye(3, dtype=int)[y].T @ np.eye(3, dtype=int)[pred]).tolist(),
    }


def block_ci(rows, diff):
    days = sorted({r["at"][:10] for r in rows})
    byday = {d: i for i, d in enumerate(days)}
    idx = [byday[r["at"][:10]] for r in rows]
    counts = np.bincount(idx)
    sums = np.bincount(idx, weights=diff)
    draws = np.random.default_rng(3602).integers(len(days), size=(3000, len(days)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(samples, [0.025, 0.975]).tolist()


def get_slice(items, mask):
    return [v for v, flag in zip(items, mask) if flag]


def histories(cache):
    hist = list(read(HISTORY))
    digest = sha(HISTORY)
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as f:
            if str(f["digest"]) == digest and str(f["code"]) == sha(DIR / "model.py"):
                return hist, f["x"]
    x = history_features(hist, hist)
    if cache:
        np.savez(cache, digest=digest, code=sha(DIR / "model.py"), x=x)
    return hist, x


def fit_tree(x, y, kind, offset=None):
    import base64

    import xgboost as xgb

    large = kind == "form"
    params = {
        "objective": "multi:softprob",
        "num_class": 3,
        "tree_method": "hist",
        "nthread": 3,
        "max_bin": 96,
        "max_depth": 5 if large else 2,
        "eta": 0.09 if large else 0.035,
        "min_child_weight": 140 if large else 55,
        "reg_lambda": 12 if large else 30,
        "subsample": 0.9,
        "colsample_bytree": 0.82,
        "seed": 714,
        "verbosity": 0,
    }
    train = xgb.DMatrix(x, label=y, base_margin=offset, nthread=3)
    booster = xgb.train(params, train, num_boost_round=110 if large else (100 if kind == "ah" else 35))
    return {"n": len(y), "tree": base64.b64encode(booster.save_raw(raw_format="ubj")).decode("ascii")}


def combine(a, b, fraction):
    return {"n": a["n"], "blend": [[1 - fraction, a], [fraction, b]]}


def select(scores, benchmark=None):
    # 命中率优先。若命中数相同，以概率的对数损失作为第二指标。
    names = [k for k in scores if k != "baseline"]
    if benchmark is not None:
        good = [k for k in names if scores[k]["logloss"] <= benchmark + 0.005]
        if good:
            names = good
    return max(names, key=lambda k: (scores[k]["accuracy"], -scores[k]["logloss"]))


def form_fit(history, x, cache=None):
    if cache:
        saved = cache.parent / "history_models.json"
        cid = sha(cache) + "-" + sha(DIR / "train.py")
        if saved.exists():
            known = json.loads(saved.read_text())
            if cid == known["key"]:
                return known["models"]
    y = np.array([label(r) for r in history])
    dates = np.array([r["at"][:10] for r in history])
    pre = dates < "2026-05-01"
    tr = dates < TEST
    val = tr & (~pre)

    def candidates(mask):
        glm = fit(x[mask], y[mask], 100.0)
        tree = fit_tree(x[mask], y[mask], "form")
        return {"logit": glm, "xgb": tree, "mixed": combine(glm, tree, 0.5)}

    scores = {name: metrics(y[val], apply_fit(m, x[val])) for name, m in candidates(pre).items()}
    best = select(scores)
    print("form validation", best, [(k, v["accuracy"]) for k, v in scores.items()], flush=True)

    def refit(mask):
        xx, yy = x[mask], y[mask]
        if best == "logit":
            return fit(xx, yy, 100.0)
        tree = fit_tree(xx, yy, "form")
        return tree if best == "xgb" else combine(fit(xx, yy, 100.0), tree, 0.5)

    frozen = refit(tr)
    test = metrics(y[~tr], apply_fit(frozen, x[~tr]))
    result = [
        frozen,
        test,
        refit(np.ones(len(x), dtype=bool)),
        {
            "train": int(pre.sum()),
            "validation": int(val.sum()),
            "test": int((~tr).sum()),
            "scores": scores,
            "selected": best,
            "from_date": "2026-05-01",
        },
    ]
    if cache:
        saved.write_text(json.dumps({"key": cid, "models": result}))
    return result


def market_fit(rows, hist, kind):
    idx = [
        i
        for i, r in enumerate(rows)
        if (r["eu"] if kind == "eu" else r["ah"] if kind == "ah" else r["eu"] and r["ah"])
    ]
    rs = [rows[i] for i in idx]
    x, off = market_input(kind, rs, hist[idx])
    y = np.array([label(r) for r in rs])
    dates = np.array([r["at"][:10] for r in rs])
    before = dates < TEST

    def offset(mask):
        return None if off is None else np.ascontiguousarray(off[mask])

    def models(mask):
        xx, yy, oo = x[mask], y[mask], offset(mask)
        penalties = (4.0, 25.0, 100.0) if kind == "ah" else (0.6 * len(yy), 3.0 * len(yy), 20.0 * len(yy))
        first, medium, heavy = [fit(xx, yy, p, oo) for p in penalties]
        tree = fit_tree(xx, yy, kind, oo)
        candidates = {
            "light": first,
            "medium": medium,
            "strong": heavy,
            "xgb": tree,
            "mixed": combine(medium, tree, 0.5),
            "conservative": combine(heavy, tree, 0.25),
        }
        if oo is not None:
            candidates["compact"] = compact_fit(xx, yy, oo, kind)
        return candidates

    predictions = {}
    folds = []
    for start, stop in itertools.pairwise(FOLDS):
        tr = dates < start
        val = (dates >= start) & (dates < stop)
        if min(tr.sum(), val.sum()) < 20:
            raise ValueError("时间段样本不足 " + kind + start)
        scores = {}
        candidates = {key: apply_fit(obj, x[val], offset(val)) for key, obj in models(tr).items()}
        if off is not None:
            candidates["baseline"] = np.exp(off[val])
        for key, p in candidates.items():
            predictions.setdefault(key, []).append(p)
            scores[key] = metrics(y[val], p)["accuracy"]
        folds.append(
            {
                "start": start,
                "stop_exclusive": stop,
                "train": int(tr.sum()),
                "n": int(val.sum()),
                "accuracy": scores,
            }
        )
    dev = before & (dates >= VAL)
    scores = {k: metrics(y[dev], np.vstack(arr)) for k, arr in predictions.items()}
    best = select(scores, scores["baseline"]["logloss"] if off is not None else None)
    print(kind, "validation", best, [(k, round(v["accuracy"], 4)) for k, v in scores.items()], flush=True)
    fixed = models(before)[best]
    final = models(np.ones(len(y), bool))[best]
    if kind == "both":
        aux, raw, _ = draw_features(rs, hist[idx], off)
        is_draw = (y == 1).astype(float)
        fixed["draw"] = fit_draw(aux[before], raw[before], is_draw[before])
        final["draw"] = fit_draw(aux, raw, is_draw)
    return (
        fixed,
        final,
        {
            "train": int((dates < VAL).sum()),
            "validation": int(dev.sum()),
            "test": int((~before).sum()),
            "folds": folds,
            "scores": scores,
            "selected": best,
        },
    )


def write_audit(rs, ps, baseline, form, asia, eu, original):
    path = DIR / "留出集逐场回测.csv"
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "比赛ID",
                "北京时间",
                "赛事",
                "主队",
                "客队",
                "欧赔家数",
                "亚盘家数",
                "赛果",
                "模型首选",
                "胜",
                "平",
                "负",
                "欧赔基准胜",
                "欧赔基准平",
                "欧赔基准负",
                "只用历史胜",
                "只用历史平",
                "只用历史负",
                "亚盘模型胜",
                "亚盘模型平",
                "亚盘模型负",
                "欧赔模型胜",
                "欧赔模型平",
                "欧赔模型负",
                "平局校准前胜",
                "平局校准前平",
                "平局校准前负",
                "样本组",
            ]
        )
        for r, p, b, h, a, e, old in zip(rs, ps, baseline, form, asia, eu, original):
            w.writerow(
                list(
                    map(
                        csv_safe,
                        [
                            r["sid"],
                            r["at"],
                            r["league"],
                            r["home"],
                            r["away"],
                            len(r["eu"]),
                            len(r["ah"]),
                            LABELS[label(r)],
                            LABELS[p.argmax()],
                        ],
                    )
                )
                + [round(float(v), 8) for v in np.concatenate([p, b, h, a, e, old])]
                + ["第一批" if chosen(r, expand=False) else "追加验证"]
            )


def run(cache=None):
    history, x = histories(cache)
    index = {r["sid"]: i for i, r in enumerate(history)}
    rows = list(read(MARKET))
    mh = x[[index[r["sid"]] for r in rows]]
    assert len(index) == len(history) and len({r["sid"] for r in rows}) == len(rows)
    assert all(history[index[r["sid"]]]["at"] == r["at"] for r in rows)
    assert all(rows[i]["at"] <= rows[i + 1]["at"] for i in range(len(rows) - 1))
    assert np.isfinite(x).all()
    meta = {
        "time": datetime.now(ZONE).isoformat(timespec="seconds"),
        "cutoff": history[-1]["at"],
        "form_features": H_NAMES,
        "history_sha256": sha(HISTORY),
        "market_sha256": sha(MARKET),
        "code_sha256": sha(DIR / "model.py"),
        "draw_sha256": sha(DIR / "draw_model.py"),
        "version": "2.0",
        "draw_method": "half_adjusted",
        "last_page": history[-1]["page"],
    }
    fixed = {}
    final = {"meta": meta}
    report = {
        "meta": meta,
        "history": json.loads((DATA / "history.json").read_text()),
        "split": {"validation_folds": FOLDS, "test_from": TEST},
        "odds": {},
        "validation": {},
        "test": {},
    }
    fixed["form"], report["test"]["all_form"], final["form"], report["validation"]["form"] = form_fit(
        history, x, cache
    )
    for k in ("eu", "ah", "both"):
        fixed[k], final[k], report["validation"][k] = market_fit(rows, mh, k)
    report["odds"]["selected"] = len(rows)
    report["odds"]["leagues"] = len({r["lg"] for r in rows})
    report["odds"]["counts"] = Counter(mode(r) for r in rows)
    report["odds"]["qualified"] = sum(len(r["eu"]) >= 6 and len(r["ah"]) >= 3 for r in rows)
    report["odds"]["time_missing"] = sum(v[3] is None for r in rows for v in r["eu"].values())
    report["odds"]["time_adjusted"] = sum(
        bool(r.get("listed_time") and r["listed_time"] != r["at"]) for r in rows
    )
    report["odds"]["league_counts"] = Counter(r["league"] for r in rows)
    for k in ("eu", "ah", "ou"):
        names = EU if k == "eu" else ASIAN
        report["odds"][k] = {
            "coverage": Counter(len(r[k]) for r in rows),
            "companies": Counter(names[c] for r in rows for c in r[k]),
        }
    mask = np.array([r["at"] >= TEST and len(r["eu"]) >= 6 and len(r["ah"]) >= 3 for r in rows])
    rs = get_slice(rows, mask)
    y = np.array([label(r) for r in rs])
    p = predict_models(fixed, rs, mh[mask])
    old = apply_fit(fixed["both"], *market_input("both", rs, mh[mask]))
    b = np.vstack([implied(r["eu"])[0] for r in rs])
    h = apply_fit(fixed["form"], mh[mask])
    a = apply_fit(fixed["ah"], *market_input("ah", rs, mh[mask]))
    e = apply_fit(fixed["eu"], *market_input("eu", rs, mh[mask]))
    assert np.allclose(p.sum(axis=1), 1) and (p > 0).all()
    for key, pred in [("fusion", p), ("consensus", b), ("history", h), ("asian", a), ("european", e)]:
        report["test"][key] = metrics(y, pred)
    report["test"]["original"] = metrics(y, old)
    extra = np.array([not chosen(r, expand=False) for r in rs])
    for key, msk in [("first_set", ~extra), ("extension", extra)]:
        if not msk.any():
            continue
        piece = {}
        for name, pred in [("model", p), ("original", old), ("consensus", b), ("history", h)]:
            piece[name] = metrics(y[msk], pred[msk])
            piece[name]["draw_brier"] = float(((pred[msk, 1] - (y[msk] == 1)) ** 2).mean())
        diff = (p.argmax(1) == y).astype(float) - (b.argmax(1) == y)
        piece["delta_accuracy_ci95"] = block_ci(get_slice(rs, msk), diff[msk])
        report["test"][key] = piece
    report["test"]["draw_groups"] = []
    for lo, hi in [(0, 0.2), (0.2, 0.25), (0.25, 0.3), (0.3, 1.01)]:
        group = (p[:, 1] >= lo) & (p[:, 1] < hi)
        if group.any():
            report["test"]["draw_groups"].append(
                {
                    "min": lo,
                    "max_exclusive": hi,
                    "n": int(group.sum()),
                    "mean": float(p[group, 1].mean()),
                    "actual": int((y[group] == 1).sum()),
                    "observed": float((y[group] == 1).mean()),
                }
            )
    report["test"]["probability_groups"] = []
    for lo, hi in [(0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.01)]:
        mask_group = (p.max(1) >= lo) & (p.max(1) < hi)
        if mask_group.any():
            report["test"]["probability_groups"].append(
                {
                    "min": lo,
                    "max_exclusive": hi,
                    "n": int(mask_group.sum()),
                    "mean": float(p[mask_group].max(1).mean()),
                    "accuracy": float(np.mean(p[mask_group].argmax(1) == y[mask_group])),
                    "baseline_accuracy": float(np.mean(b[mask_group].argmax(1) == y[mask_group])),
                }
            )
    top5 = np.array([r["lg"] in ("36", "8", "11", "31", "34") for r in rs])
    report["test"]["top5"] = {"model": metrics(y[top5], p[top5]), "consensus": metrics(y[top5], b[top5])}
    report["test"]["other"] = {
        "model": metrics(y[~top5], p[~top5]),
        "consensus": metrics(y[~top5], b[~top5]),
    }
    report["test"]["delta_logloss_ci95"] = block_ci(rs, logloss(y, p) - logloss(y, b))
    report["test"]["delta_accuracy_ci95"] = block_ci(
        rs, (p.argmax(1) == y).astype(float) - (b.argmax(1) == y)
    )
    testmask = np.array([r["at"] >= TEST for r in rows])
    test_rows = get_slice(rows, testmask)
    report["test"]["all_selected"] = metrics(
        np.array([label(r) for r in test_rows]), predict_models(fixed, test_rows, mh[testmask])
    )
    write_audit(rs, p, b, h, a, e, old)
    for name, obj in [("metrics.json", report), ("model.json", final)]:
        temp = DIR / (name + ".tmp")
        temp.write_text(
            json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        temp.replace(DIR / name)
    for key, val in report["test"].items():
        print(
            key,
            {k: val[k] for k in ("n", "accuracy", "logloss", "brier")}
            if isinstance(val, dict) and "n" in val
            else "see metrics.json",
        )
    print("full retrain", {k: v["n"] for k, v in final.items() if k != "meta"})


if __name__ == "__main__":
    from upgrade import main

    main()
