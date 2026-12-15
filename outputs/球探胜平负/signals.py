"""新增模型只接收已完场战绩和初盘字段。模型输入与输出均为主胜、平局、客胜顺序。"""

from datetime import datetime

import numpy as np
from draw_model import combine, covering, draw_features, poisson, predict_draw, solve
from model import apply_fit, market_input, softmax


def no_prices(spec, base, extra):
    w = spec["weight"]
    out = np.zeros((len(base), 3))
    if w < 1:
        out += (1 - w) * apply_fit(spec["base"], base)
    if w > 0:
        out += w * apply_fit(spec["extra"], np.column_stack((base, extra)))
    return out


def price_views(rows):
    positions, prices, ids, times = [], [], [], []
    for i, r in enumerate(rows):
        for code, v in r["eu"].items():
            positions.append(i)
            prices.append(v[:3])
            ids.append(code)
            times.append(
                min(
                    1440,
                    max(
                        0,
                        (datetime.fromisoformat(r["at"]) - datetime.fromisoformat(v[3])).total_seconds()
                        / 3600,
                    ),
                )
                if v[3]
                else 168.0
            )
    pos = np.array(positions)
    price = np.asarray(prices, float)
    inv = 1 / price
    g = inv.sum(axis=1)
    fair = inv / g[:, None]
    # 以幂指数去除返还率影响，允许高低赔率承担不同份额。
    q = solve(len(price), 0.6, 3.0, -np.ones(len(price)), lambda a: -(inv ** a[:, None]).sum(1))
    power = inv ** q[:, None]
    power /= power.sum(1)[:, None]
    hours = np.asarray(times)
    age = np.log1p(hours)

    def group(arr, weight):
        return (
            np.column_stack([np.bincount(pos, weights=weight * c) for c in arr.T])
            / np.bincount(pos, weights=weight)[:, None]
        )

    base = group(fair, np.ones(len(price)))
    sharp_weights = np.clip(0.055 / np.maximum(0.01, g - 1), 0.3, 3)
    preferred = np.array([2 if k in ("177", "545", "281") else 1 for k in ids])
    early = group(fair, (hours + 10) ** 0.55)
    late = group(fair, (hours + 10) ** (-0.75))
    return {
        "mean": base,
        "avgprice": group(price, np.ones(len(price))),
        "late": late,
        "early": early,
        "power": group(power, sharp_weights),
        "sharp": group(fair, sharp_weights * preferred),
        "age": group(age[:, None], np.ones(len(price))),
        "var": group((fair - base[pos]) ** 2, np.ones(len(price))) ** 0.5,
    }


def single_line(hcap, goals, pcover, pover):
    # 逐公司求解大小球与让球。把每一档四分之一盘口拆成两档，再对走盘作条件化。
    n = len(hcap)
    grid = np.arange(23)
    wins, live = covering(grid, goals)

    def over(mu):
        p = poisson(mu, grid)
        return (wins * p).sum(1) / np.maximum((live * p).sum(1), 1e-12)

    mu = solve(n, 0.08, 10, pover, over)
    boundary = []
    for val in (np.floor(hcap * 2) / 2, np.ceil(hcap * 2) / 2):
        offset = grid[None, :] + val[:, None]
        k1 = np.clip(np.floor(offset).astype(int) + 1, 0, len(grid))
        k2 = np.clip(np.ceil(offset).astype(int), 0, len(grid))
        boundary.append((k1, k2))

    def spread(frac):
        a = poisson(mu * (1 - frac), grid)
        cdf = np.column_stack([np.zeros(n), np.cumsum(poisson(mu * frac, grid), axis=1)])
        win = lost = 0
        for i, j in boundary:
            win = win + ((1 - np.take_along_axis(cdf, i, axis=1)) * a).sum(1)
            lost = lost + (np.take_along_axis(cdf, j, axis=1) * a).sum(1)
        return win / np.maximum(win + lost, 1e-12)

    frac = solve(n, 0.001, 0.999, pcover, spread)
    h = poisson(mu * frac, grid)
    a = poisson(mu * (1 - frac), grid)
    draw = (h * a).sum(1)
    hw = (np.cumsum(a, axis=1)[:, :-1] * h[:, 1:]).sum(1)
    result = np.clip(np.column_stack([hw, draw, 1 - hw - draw]), 1e-5, 1.0)
    return result / result.sum(1)[:, None], mu, mu * (2 * frac - 1)


def asian_views(rows):
    positions, lines = [], []
    for i, row in enumerate(rows):
        for k, (h, g, a) in row["ah"].items():
            if not row.get("ou", {}).get(k):
                continue
            hi, total, low = row["ou"][k]
            positions.append(i)
            lines.append([g, total, (1 + a) / (2 + h + a), (1 + low) / (2 + hi + low)])
    if not lines or len(set(positions)) != len(rows):
        raise ValueError("逐公司让球与大小球需要同一家公司提供")
    x = np.array(lines, float)
    pos = np.array(positions)
    parts = [single_line(*x[i : i + 1024].T) for i in range(0, len(x), 1024)]
    probs, mu, diff = [np.concatenate(c) for c in zip(*parts)]

    def mean(a):
        return np.column_stack([np.bincount(pos, weights=col) for col in a.T]) / np.bincount(pos)[:, None]

    meanprob = mean(probs)
    dispersion = mean((probs - meanprob[pos]) ** 2) ** 0.5
    return meanprob, mean(np.column_stack((mu, diff))), dispersion


def adequate(r):
    return len(r.get("eu", {})) >= 6 and len(r.get("ah", {})) >= 3


def can_blend(r):
    return bool(r.get("eu") and r.get("ah") and (r["ah"].keys() & r.get("ou", {}).keys()))


def build_inputs(rows, base, ctx, form):
    legacy, off = market_input("both", rows, base)
    aux, raw, _ = draw_features(rows, base, off)
    ev = price_views(rows)
    q = ev["mean"]
    asia, goals, spread = asian_views(rows)
    assert np.allclose(q, np.exp(off))
    shape = np.column_stack(
        [
            np.log(asia[:, 0] / asia[:, 2]),
            np.log(asia[:, 1]),
            goals,
            spread[:, 0] + spread[:, 2],
            spread[:, 1],
        ]
    )
    # 独立亚盘路径完全不使用欧赔。与只看战绩的路径也分开。
    independent = np.column_stack(
        [shape, form[:, :2], base[:, [0, 10, 11, 18, 23]], ctx[:, [0, 4, 9, 13, 14, 18, 19, 29]]]
    )
    timing = np.column_stack(
        [
            (ev["late"] - ev["early"])[:, :2],
            (ev["sharp"] - q)[:, :2],
            (ev["power"] - q)[:, :2],
            ev["age"],
            ev["var"][:, 1],
        ]
    )
    side = np.column_stack(
        [
            np.log(q[:, 0] / q[:, 2]),
            np.log(q[:, 1]),
            (asia - q)[:, :2],
            (form - q)[:, :2],
            timing,
            goals[:, 0],
            base[:, [9, 10, 11, 12, 25]],
            ctx[:, [4, 5, 6, 9, 13, 14, 21, 25]],
        ]
    )
    blend = 0.4 * q + 0.25 * ev["late"] + 0.15 * ev["power"] + 0.20 * asia
    wide = np.column_stack((legacy, side, ctx))
    return {
        "old": legacy,
        "offset": off,
        "aux": aux,
        "raw": raw,
        "eu": q,
        "price": ev["avgprice"],
        "side": side,
        "full": wide,
        "prior": np.log(blend),
        "shape": independent,
        "ahprior": np.log(asia),
        "form": form,
        "line": asia,
        "late": ev["late"],
    }


def rank_inputs(d):
    # 将其余两项按平均初赔排序，分别拟合热门是否能胜出和热门落败后的分布。
    order = np.argsort(d["price"], axis=1, kind="stable")

    def arranged(a):
        return np.take_along_axis(a, order, axis=1)

    q = arranged(d["eu"])
    x = np.column_stack(
        [
            q[:, 0],
            q[:, 1] - q[:, 2],
            order[:, 0] == 0,
            order[:, 1] == 1,
            (arranged(d["line"]) - q)[:, :2],
            (arranged(d["late"]) - q)[:, :2],
            (arranged(d["form"]) - q)[:, :2],
            d["side"][:, [12, 14, 16, 17, 18, 19]],
            (1 - order[:, 0])[:, None] * d["side"][:, [20, 22, 24, 25]],
        ]
    )
    return order, x, np.log(q[:, 0] / (1 - q[:, 0])), np.log(q[:, 1] / q[:, 2])


def favorite_model(spec, d):
    order, x, first, second = rank_inputs(d)
    a = predict_draw(spec["favorite"], x, first)
    b = predict_draw(spec["runner"], x, second)
    proba = np.column_stack([a, (1 - a) * b, (1 - a) * (1 - b)])
    return np.take_along_axis(proba, np.argsort(order, axis=1), axis=1)


def views(spec, data):
    off = data["offset"]
    old = apply_fit(spec["old"], data["old"], off)
    draw = predict_draw(spec["draw"], data["aux"], data["raw"])
    old = combine(old, (old[:, 1] + draw) / 2)
    aa = apply_fit(spec["noeu"], data["shape"], data["ahprior"])
    side = apply_fit(spec["side"], data["side"], data["prior"])
    full = apply_fit(spec["full"], data["full"], off)
    tree = apply_fit(spec["tree"], data["full"], data["prior"])
    form = data["form"]
    pooled = 0.40 * side + 0.25 * old + 0.20 * tree + 0.15 * aa
    indep = 0.68 * aa + 0.32 * form

    # 独立战绩和亚洲初盘意见在实力接近时具有更大的决策影响。
    def disagree(p):
        gap = np.sort(p, axis=1)[:, 2] - np.sort(p, axis=1)[:, 1]
        weight = (0.42 * np.clip(1 - gap / 0.23, 0, 1))[:, None]
        return (1 - weight) * p + weight * indep

    return {
        "retrained": old,
        "ranked": favorite_model(spec, data),
        "calibrated": side,
        "full": full,
        "tree": tree,
        "noeu": aa,
        "pooled": pooled,
        "weighted": 0.75 * pooled + 0.25 * indep,
        "independent": indep,
        "contrary": disagree(pooled),
        "close_form": disagree(full),
        "old_close": disagree(old),
        "close_tree": disagree(tree),
        "close_side": disagree(side),
        "form": form,
        "eu": data["eu"],
    }


def label_market(r):
    if not r.get("eu"):
        return None
    av = np.asarray([v[:3] for v in r["eu"].values()], float).mean(0)
    return int(av.argmin()) if (np.isclose(av, av.min(), rtol=0, atol=1e-10)).sum() == 1 else -1


def with_anchor(pred, anchor):
    """让旧模型在相同数据上参与比较。对独立证据和热门判断分歧的场次单独检验。"""
    pred["v2"] = anchor
    pred["rank_mix"] = 0.7 * anchor + 0.3 * pred["ranked"]
    market = pred["eu"]
    f = market.argmax(1)
    vote = pred["noeu"].argmax(1)
    consensus = (vote == pred["form"].argmax(1)) & (vote != f)
    weak = (np.sort(market, axis=1)[:, 2] - np.sort(market, axis=1)[:, 1]) < 0.16
    backed = (anchor.argmax(1) != f) & (
        (anchor.argmax(1) == vote) | (anchor.argmax(1) == pred["form"].argmax(1))
    )
    pred["anchor_pool"] = 0.80 * anchor + 0.20 * pred["pooled"]
    pred["anchor_side"] = 0.75 * anchor + 0.25 * pred["calibrated"]
    pred["anchor_evidence"] = np.where(
        (consensus & weak)[:, None], 0.65 * anchor + 0.35 * pred["independent"], anchor
    )
    pred["anchor_weak"] = np.where(weak[:, None], 0.90 * anchor + 0.1 * pred["independent"], pred["pooled"])
    pred["anchor_confirm"] = np.where((backed | consensus)[:, None], anchor, pred["pooled"])
    for k, scale in (("residual", 1.35), ("residual_strong", 1.7)):
        pred[k] = softmax(np.log(market) + scale * (np.log(anchor) - np.log(market)))
    pred["supported"] = np.where((consensus | backed)[:, None], pred["residual_strong"], pred["anchor_pool"])
    pred["rank_confirm"] = np.where((pred["ranked"].argmax(1) != f)[:, None], pred["rank_mix"], anchor)
    return pred


def anchor_prediction(spec, d):
    p = apply_fit(spec["old"], d["old"], d["offset"])
    new = predict_draw(spec["draw"], d["aux"], d["raw"])
    return combine(p, (p[:, 1] + new) / 2)


def infer(spec, rows, base, context):
    """保留每一场独立战绩概率，缺报价时按实际可用数据选择模型。"""
    form = no_prices(spec["form"], base, context)
    out = form.copy()
    alt = [None for _ in rows]
    groups = {"both": [], "old": [], "eu": [], "ah": []}
    for i, r in enumerate(rows):
        if can_blend(r):
            groups["both"].append(i)
        elif r.get("eu") and r.get("ah"):
            groups["old"].append(i)
        elif r.get("eu"):
            groups["eu"].append(i)
        elif r.get("ah"):
            groups["ah"].append(i)
    for key, ix in groups.items():
        if not ix:
            continue
        batch = [rows[i] for i in ix]
        if key == "both":
            inp = build_inputs(batch, base[ix], context[ix], form[ix])
            estimates = with_anchor(views(spec["both"], inp), anchor_prediction(spec["anchor"], inp))
            out[ix] = estimates[spec["meta"]["model"]]
            for i, p in zip(ix, estimates["noeu"]):
                alt[i] = p.tolist()
        elif key == "old":
            x, off = market_input("both", batch, base[ix])
            out[ix] = apply_fit(spec["both"]["old"], x, off)
        else:
            x, off = market_input(key, batch, base[ix])
            out[ix] = apply_fit(spec[key], x, off)
            if key == "ah":
                for i in ix:
                    alt[i] = out[i].tolist()
    return out, form, alt
