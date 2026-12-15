"""保留三项概率。仅在有初盘支持的接近场次优先考虑平局，沿用旧版同批双选名额。"""

import numpy as np

VERSION = "3.1"


def promoted(p, support, policy):
    peak = p.max(1)
    raw = p.argmax(1)
    use = (
        (raw != 1)
        & support
        & (p[:, 1] >= policy["floor"])
        & (peak - p[:, 1] <= policy["margin"])
    )
    return np.where(use, 1, raw)


def alternatives(p, pick, full, old_mask, policy):
    """保留原双选数量。只有初盘齐全的场次可竞争名额。"""
    left = p.copy()
    ii = np.arange(len(p))
    left[ii, pick] = -1
    ordinary = left.argmax(1)
    close = (p[:, 1] >= policy["second_min"]) & (
        p.max(1) - p[:, 1] <= policy["second_gap"]
    )
    prefer_draw = (pick != 1) & close & (left.max(1) - p[:, 1] <= policy["tie"])
    second = np.where(prefer_draw, 1, ordinary)
    has_draw = (pick == 1) | (second == 1)
    value = p[ii, second]
    bonus = has_draw & close
    possible = full & (old_mask | (bonus & (value >= policy["second_min"])))
    score = value + policy["bonus"] * bonus
    return second, np.where(possible, score, -1)


def choose_for_batch(p, ids, support, full, old, rule):
    pick = promoted(p, support, rule)
    second, score = alternatives(p, pick, full, old, rule)
    selected = np.lexsort((ids, -score))[: int(old.sum())]
    accepted = np.zeros(len(p), bool)
    accepted[selected] = True
    if np.any(accepted & (~full | (score < 0))):
        raise ValueError("平局双选未通过初盘门槛")
    return pick, np.where(accepted, second, -1)
