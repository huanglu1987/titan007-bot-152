"""将独立泊松的进球分布与欧赔、历史统计一起用于平局校准。"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def markets(rows, kind):
    """取公司平均盘口和各公司分别去水后的概率。让球为正表示主队让球。"""
    line, chance = [], []
    for r in rows:
        vals = r.get(kind, {}).values()
        if not vals:
            line.append(2.5 if kind == "ou" else 0)
            chance.append(0.5)
            continue
        water, goal, other = np.asarray(list(vals)).T
        line.append(np.mean(goal))
        chance.append(np.mean((1 + other) / (2 + water + other)))
    return np.round(np.asarray(line) * 4) / 4, np.asarray(chance)


def covering(scores, line):
    """对四分之一盘口均分两档，走盘不计入胜负。"""
    twice = line[:, None] * 2
    low, high = np.floor(twice), np.ceil(twice)
    up = (2 * scores > low).astype(float) + (2 * scores > high)
    down = (2 * scores < low).astype(float) + (2 * scores < high)
    return up, up + down


def poisson(lam, grid):
    weights = np.r_[1.0, 1 / np.cumprod(grid[1:].astype(float))]
    return np.exp(-lam[:, None]) * np.power(lam[:, None], grid[None, :]) * weights[None, :]


def solve(n, a, b, target, f):
    left, right = np.full(n, a), np.full(n, b)
    for _ in range(19):
        mid = (left + right) / 2
        below = f(mid) < target
        left, right = np.where(below, mid, left), np.where(below, right, mid)
    return (left + right) / 2


def poisson_prior(rows):
    """以大小球推算总进球均值，再根据让球估计双方份额。独立泊松仅作为待验证的候选。"""
    n = len(rows)
    if n > 512:
        groups = [poisson_prior(rows[i : i + 512]) for i in range(0, n, 512)]
        return tuple(np.concatenate(parts) for parts in zip(*groups))
    total, over = markets(rows, "ou")
    spread, home = markets(rows, "ah")
    goals = np.arange(23)
    wins, live = covering(goals, total)

    def goal_chance(mu):
        pm = poisson(mu, goals)
        return (pm * wins).sum(1) / (pm * live).sum(1)

    mu = solve(n, 0.1, 10.0, over, goal_chance)
    diff = goals[:, None] - goals[None, :]
    cover, settled = covering(diff.ravel(), spread)

    def winning_chance(fraction):
        hp = poisson(mu * fraction, goals)
        ap = poisson(mu * (1 - fraction), goals)
        pm = (hp[:, :, None] * ap[:, None, :]).reshape(n, -1)
        return (pm * cover).sum(1) / np.maximum((pm * settled).sum(1), 1e-12)

    share = solve(n, 0.001, 0.999, home, winning_chance)
    hp, ap = poisson(mu * share, goals), poisson(mu * (1 - share), goals)
    draw = (hp * ap).sum(1)
    return draw, mu, abs(share - 0.5)


def fit_draw(x, offset, target):
    avg = x.mean(0)
    scale = np.maximum(x.std(0), 1e-5)
    z = np.column_stack([np.clip((x - avg) / scale, -5, 5), np.ones(len(x))])
    lam = np.full(z.shape[1], 0.25)
    lam[-1] = 0.025

    def loss(w):
        v = z @ w + offset
        score = np.mean(np.logaddexp(v, 0) - target * v) + 0.5 * np.dot(lam, w**2)
        grad = z.T @ (expit(v) - target) / len(v) + lam * w
        return score, grad

    result = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return {"mean": avg.tolist(), "scale": scale.tolist(), "coef": result.x.tolist(), "n": len(target)}


def combine(p, draw):
    out = p * ((1 - draw) / (1 - p[:, 1]))[:, None]
    out[:, 1] = draw
    return out


def draw_features(rows, hist, offset):
    prior, mu, skew = poisson_prior(rows)
    base = np.exp(offset[:, 1])
    raw = logit(np.clip(base, 0.001, 0.999))
    aux = np.column_stack(
        [raw, prior - base, mu, skew, hist[:, 10], hist[:, 11], abs(hist[:, 23]), hist[:, 20]]
    )
    return aux, raw, prior


def predict_draw(spec, aux, raw):
    w = np.asarray(spec["coef"])
    z = np.clip((aux - np.asarray(spec["mean"])) / np.asarray(spec["scale"]), -5, 5)
    return expit(raw + z @ w[:-1] + w[-1])


def calibrated(spec, p, rows, hist, offset):
    aux, raw, _ = draw_features(rows, hist, offset)
    corrected = predict_draw(spec, aux, raw)
    has_total = np.asarray([bool(r.get("ou")) for r in rows])
    return combine(p, np.where(has_total, (p[:, 1] + corrected) / 2, p[:, 1]))
