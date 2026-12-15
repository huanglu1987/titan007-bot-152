"""首选不随同批场次变化。双选只在初盘充分且第二项有竞争力时出现。"""

from collections import defaultdict

import numpy as np
from model import LABELS, implied
from signals import adequate, label_market
from 平局专项.policy import choose_for_batch


def rank(p):
    return np.argsort(-np.asarray(p), axis=-1, kind="stable")


def allowed(n):
    return max(1, n // 4) if n else 0


def price_comparison(prices, first, second=""):
    """同一场同样选一项或两项。把首选互换与实际覆盖结果变化分开。"""
    if prices is None:
        return "数据不足"
    order = np.argsort(prices, kind="stable")
    low, middle, high = (float(prices[i]) for i in order)
    if middle - low <= 1e-10:
        return "初赔并列"
    fav, other = LABELS[order[0]], LABELS[order[1]]
    if fav not in (first, second):
        return "低赔未入选"
    if second:
        if high - middle <= 1e-10:
            return "次低并列"
        if other not in (first, second):
            return "改选高赔项"
        if first != fav:
            return "只换顺序"
    return "相同"


def choose(rows, p, policy):
    p = np.asarray(p, float)
    ordered = rank(p)
    scores = np.take_along_axis(p, ordered, axis=1)
    a, b, c = scores.T
    eligible = np.array([adequate(r) for r in rows], bool)
    cond = (
        eligible
        & (b >= policy["minimum"])
        & ((a - b) <= policy["gap"])
        & ((b - c) >= policy["separation"])
    )
    # 只给符合门槛的一小部分比赛双选。优先让第二项概率较高的比赛进入。
    selected = np.array(
        sorted(
            np.flatnonzero(cond), key=lambda i: (-b[i], a[i] - b[i], rows[i]["sid"])
        )[: allowed(len(rows))],
        dtype=int,
    )
    mask = np.zeros(len(rows), bool)
    mask[selected] = True
    return mask


def day_batches(rows):
    days = defaultdict(list)
    for i, r in enumerate(rows):
        days[r["at"][:10]].append(i)
    return [np.array(ids) for ids in days.values()]


def audit_choices(rows, p, policy, benchmark):
    """按北京时间自然日模拟查询。让欧赔基准逐日得到相同数量的双选。"""
    mask = np.zeros(len(rows), bool)
    control = mask.copy()
    second = np.sort(benchmark, axis=1)[:, 1]
    for ids in day_batches(rows):
        mask[ids] = choose([rows[i] for i in ids], p[ids], policy)
        count = int(mask[ids].sum())
        control[sorted(ids, key=lambda i: (-second[i], rows[i]["sid"]))[:count]] = True
    return mask, control


def annotate(rows, policy):
    if not rows:
        return
    p = np.array([r["probs"] for r in rows])
    dual = choose(rows, p, policy)
    raw = rank(p)
    picks = raw[:, 0]
    seconds = np.where(dual, raw[:, 1], -1)
    if "draw" in policy:
        full = np.array([adequate(r) for r in rows])
        support = np.array(
            [
                (
                    len(r.get("eu", {})) >= 3
                    and bool(r.get("ah"))
                    and bool(r["ah"].keys() & r.get("ou", {}).keys())
                )
                or (not r.get("eu") and not r.get("ah") and r.get("samples", 0) >= 3)
                for r in rows
            ]
        )
        picks, seconds = choose_for_batch(
            p, np.array([r["sid"] for r in rows]), support, full, dual, policy["draw"]
        )
    for r, order, i, j in zip(rows, raw, picks, seconds):
        two = j >= 0
        r["raw_pick"] = LABELS[order[0]]
        r["draw_note"] = (
            "平局优先"
            if i == 1 and i != order[0]
            else "平局概率最高"
            if i == 1
            else "平局次选"
            if j == 1
            else ""
        )
        r["pick"] = LABELS[i]
        r["second"] = LABELS[j] if two else ""
        r["choice"] = r["pick"] + (" / " + r["second"] if two else "")
        r["combined"] = float(r["probs"][i] + (r["probs"][j] if two else 0))
        m = label_market(r)
        r["favorite"] = "无初赔" if m is None else "并列" if m == -1 else LABELS[m]
        r["against"] = bool(m is not None and m >= 0 and m != i)
        r["diff_form"] = bool(
            m is not None and m >= 0 and np.argmax(r["form_probs"]) != m
        )
        r["edge"] = None
        r["favorite_drop"] = None
        r["market_probs"] = None
        r["market_avgs"] = None
        r["notice"] = "无欧赔" if m is None else "初赔并列" if m == -1 else "同向"
        if r.get("eu"):
            fair = implied(r["eu"])[0]
            r["market_probs"] = fair.tolist()
            r["market_avgs"] = (
                np.asarray([v[:3] for v in r["eu"].values()]).mean(0).tolist()
            )
            if m >= 0:
                drop = float(fair[m] - r["probs"][m])
                r["favorite_drop"] = drop
                r["edge"] = float(r["probs"][i] - fair[i])
                if r["against"]:
                    r["notice"] = "首选不同"
                elif adequate(r) and drop >= 0.025 and r["diff_form"]:
                    r["notice"] = "热门下调"
                elif r["diff_form"]:
                    r["notice"] = "战绩分歧"
        if not adequate(r):
            r["notice"] = "数据不足" if m is not None else "无欧赔"
        r["comparison"] = price_comparison(
            r["market_avgs"] if adequate(r) else None, r["pick"], r["second"]
        )
