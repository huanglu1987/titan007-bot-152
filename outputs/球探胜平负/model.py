"""仅使用已完场历史和赛前初盘。训练和在线预测使用同一特征流程。"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from datetime import datetime
from statistics import fmean, pstdev

import numpy as np

LABELS = ("主胜", "平局", "客胜")
# 让已开始但尚未结束的比赛无法参与下一场特征。
LAG_H = 8
H_NAMES = (
    "elo差",
    "elo差绝对值",
    "近6场积分差",
    "近6场净胜球差",
    "近6场总进球",
    "近6场积分差绝对值",
    "赛程间隔差",
    "交手优势",
    "主队近期主场与客队近期客场积分差",
    "赛事主场优势",
    "赛事平局率",
    "赛事均进球",
    "中立",
    "历史样本量",
    "两队近期样本数差",
    "重要赛事",
    "主队进球强度",
    "客队进球强度",
    "进球强度差",
    "进球强度差绝对值",
    "合计进球强度",
    "攻强差",
    "防强差",
    "长期评级差",
    "长期评级差绝对值",
    "两队短休天数差",
    "实力预期与最近结果差",
)


def label(row):
    return 0 if row["hg"] > row["ag"] else (1 if row["hg"] == row["ag"] else 2)


def hour(at):
    d = datetime.fromisoformat(at)
    return d.toordinal() * 24 + d.hour + d.minute / 60


class Team:
    __slots__ = ("attack", "away", "defense", "elo", "home", "last", "recent", "slow", "surprise")

    def __init__(self):
        self.elo = 0.0
        self.attack = self.defense = self.slow = self.surprise = 0.0
        self.recent = deque(maxlen=6)
        self.home = deque(maxlen=5)
        self.away = deque(maxlen=5)
        self.last = None

    def rating(self, tm):
        return self.elo * (0.7 ** (max(0, tm - self.last - 40 * 24) / (120 * 24))) if self.last else 0.0

    def strength(self, tm):
        decay = 0.5 ** ((tm - self.last) / (460 * 24)) if self.last else 1
        return (self.attack * decay, self.defense * decay, self.slow * decay)

    def adjust(self, tm, gf, ga, slow_change, upset):
        attack, defense, slow = self.strength(tm)
        self.attack = max(-1.0, min(1.0, 0.98 * attack + 0.048 * max(-3, min(3, gf))))
        self.defense = max(-1.0, min(1.0, 0.98 * defense - 0.048 * max(-3, min(3, ga))))
        self.slow = slow + slow_change
        self.surprise = 0.72 * self.surprise + 0.28 * upset

    def update(self, tm, home, delta, scored, against):
        self.elo = self.rating(tm) + delta
        self.last = tm
        pts = 3 if scored > against else int(scored == against)
        self.recent.append((tm, pts, scored - against, scored + against))
        (self.home if home else self.away).append((tm, pts))

    def form(self, tm, home):
        since = tm - 180 * 24
        recent = [x for x in self.recent if x[0] >= since]
        n = len(recent)
        p = (sum(x[1] for x in recent) + 2.7) / (n + 2)
        gd = sum(max(-5, min(5, x[2])) for x in recent) / (n + 2)
        goals = (sum(min(x[3], 9) for x in recent) + 5.4) / (n + 2)
        rest = min(14, (tm - self.last) / 24) if self.last else 7
        split = [p for t, p in (self.home if home else self.away) if t >= since]
        return p, gd, goals, rest, (sum(split) + 4.05) / (len(split) + 3), n


class FormTable:
    def __init__(self):
        self.teams = defaultdict(Team)
        self.leagues = defaultdict(lambda: [0, 0, 0, 0])
        self.pairs = {}

    def goals(self, r, tm, ht, at):
        n, adv, _, goals = self.leagues[r["lg"]]
        mu = (goals + 108) / (n + 40) / 2
        edge = max(-0.15, min(0.35, 0.85 * (adv + 5) / (n + 40))) * (1 - r["neutral"])
        ha, hd, hs = ht.strength(tm)
        aa, ad, ass = at.strength(tm)
        gh = mu * math.exp(min(1.4, ha - ad + edge))
        ga = mu * math.exp(min(1.4, aa - hd - edge))
        return gh, ga, ha - aa, hd - ad, (hs - ass) / 100

    def update(self, r, tm):
        lg, h, a = r["lg"], r["home"], r["away"]
        ht, at = self.teams[lg, h], self.teams[lg, a]
        home, away = r["hg"], r["ag"]
        result = (home > away) - (home < away)
        expected = 1 / (1 + 10 ** ((at.rating(tm) - ht.rating(tm) - 55 * (1 - r["neutral"])) / 400))
        upset = (result + 1) * 0.5 - expected
        delta = 25 * upset * (1 + 0.35 * math.log(max(1, abs(home - away))))
        gh, ga, _, _, slow = self.goals(r, tm, ht, at)
        slower = 1 / (1 + 10 ** (-(slow + 0.55 * (1 - r["neutral"])) / 4))
        ds = 14 * ((result + 1) * 0.5 - slower)
        ht.adjust(tm, home - gh, away - ga, ds, upset)
        at.adjust(tm, away - ga, home - gh, -ds, -upset)
        ht.update(tm, True, delta, home, away)
        at.update(tm, False, -delta, away, home)
        stats = self.leagues[lg]
        stats[0] += 1
        stats[1] += result
        stats[2] += int(home == away)
        stats[3] += min(home + away, 10)
        self.pairs[lg, min(h, a), max(h, a)] = (tm, result if h < a else -result)

    def features(self, r, tm):
        lg, h, a = r["lg"], r["home"], r["away"]
        ht, at = self.teams[lg, h], self.teams[lg, a]
        d = (ht.rating(tm) - at.rating(tm)) / 100
        hp, hg, htot, hr, hh, hn = ht.form(tm, True)
        ap, ag, atot, ar, aa, an = at.form(tm, False)
        n, adv, draw, goals = self.leagues[lg]
        t, v = self.pairs.get((lg, min(h, a), max(h, a)), (0, 0))
        h2h = (v if h < a else -v) if tm - t <= 370 * 24 else 0
        gh, ga, attack, defense, slow = self.goals(r, tm, ht, at)
        return [
            d,
            abs(d),
            hp - ap,
            hg - ag,
            (htot + atot) / 2,
            abs(hp - ap),
            hr - ar,
            h2h,
            hh - aa,
            (adv + 5) / (n + 40),
            (draw + 10) / (n + 40),
            (goals + 108) / (n + 40),
            r["neutral"],
            min(hn, an),
            hn - an,
            r["major"],
            gh,
            ga,
            gh - ga,
            abs(gh - ga),
            gh + ga,
            attack,
            defense,
            slow,
            abs(slow),
            max(0, 5 - hr) - max(0, 5 - ar),
            ht.surprise - at.surprise,
        ]


def history_features(history, targets):
    """输入按北京时间排序。在时点 t 仅纳入开赛时间不晚于 t-8h 的历史完场比赛。"""
    table = FormTable()
    it = iter(history)
    r = next(it, None)
    rt = hour(r["at"]) if r else float("inf")
    prev = -1
    out = np.empty((len(targets), len(H_NAMES)), dtype=float)
    for i, row in enumerate(targets):
        tm = hour(row["at"])
        if tm < prev:
            raise ValueError("比赛必须按时间排序")
        prev = tm
        while rt <= tm - LAG_H:
            table.update(r, rt)
            r = next(it, None)
            rt = hour(r["at"]) if r else float("inf")
        out[i] = table.features(row, tm)
    return out


def softmax(z):
    ex = np.exp(z - z.max(axis=1, keepdims=True))
    return ex / ex.sum(axis=1, keepdims=True)


def apply_fit(spec, x, offset=None):
    if "blend" in spec:
        return sum(w * apply_fit(member, x, offset) for w, member in spec["blend"])
    if "tree" in spec:
        import base64

        import xgboost as xgb

        tree = xgb.Booster()
        tree.load_model(bytearray(base64.b64decode(spec["tree"])))
        tree.set_param({"nthread": 2})
        out = tree.inplace_predict(np.ascontiguousarray(x), base_margin=offset).astype(float)
        return out / out.sum(axis=1, keepdims=True)
    z = (x - np.asarray(spec["mean"])) / np.asarray(spec["scale"])
    logits = np.clip(z, -5, 5) @ np.asarray(spec["coef"]) + np.asarray(spec["bias"])
    return softmax(logits if offset is None else logits + offset)


def implied(eu):
    # 先对每家公司去除返还率差异，再等权平均，避免低返还率公司获得更多权重。
    inv = 1 / np.array([v[:3] for v in eu.values()], float)
    q = inv / inv.sum(axis=1, keepdims=True)
    return q.mean(axis=0), q.std(axis=0), float(inv.sum(axis=1).mean() - 1)


def line_features(row):
    def summarize(prices, default):
        if not prices:
            return [default, 0, 0, 0]
        h, g, a = zip(*prices.values())
        return [
            fmean(g),
            fmean(1 / (1 + x) - 1 / (1 + y) for x, y in zip(h, a)),
            pstdev(g),
            fmean(1 / (1 + x) + 1 / (1 + y) - 1 for x, y in zip(h, a)),
        ]

    ah = summarize(row.get("ah"), 0)
    ou = summarize(row.get("ou"), 2.6)
    line = ah[0] + 2.1 * ah[1]
    return [line, abs(line), ou[0] + 2.1 * ou[1], *ah, *ou, int(not row.get("ou"))]


def market_input(kind, rows, hist):
    """欧赔模型以去水概率的对数为基准，拟合偏差。缺亚盘时不填假盘口。"""
    offsets = []
    features = []
    for row, h in zip(rows, hist):
        # 近况、联赛信息均来自时间滚动的基础特征，不把赛果或样本内预测送入初盘模型。
        form = [h[i] for i in (0, 2, 3, 9, 10, 11, 12, 18, 20, 23, 25, 26)]
        if kind == "ah":
            lf = line_features(row)
            features.append(lf[:3] + [lf[4], lf[8], lf[11]] + form)
            continue
        p, spread, margin = implied(row["eu"])
        logp = np.log(p)
        offsets.append(logp)
        ratio = logp[0] - logp[2]
        x = [ratio, abs(ratio), logp[1], p[0] - p[2], spread[0] + spread[2], spread[1], margin]
        for cid in ("177", "545", "281", "115", "1017"):
            odds = row["eu"].get(cid)
            if odds:
                inv = 1 / np.array(odds[:3])
                q = inv / inv.sum()
                x.extend([q[0] - p[0], q[1] - p[1]])
            else:
                x.extend([0.0, 0.0])
        # 只比较不同公司的首报，绝不读取同一家后续变化或临场价格。
        timed = sorted((v[3], v[:3]) for v in row["eu"].values() if v[3])
        if len(timed) >= 6:
            early = implied(dict(enumerate([a[1] for a in timed[:3]])))[0]
            late = implied(dict(enumerate([a[1] for a in timed[-3:]])))[0]
            x.extend((late[0] - early[0], late[1] - early[1]))
        else:
            x.extend((0.0, 0.0))
        if kind == "both":
            lf = line_features(row)
            discrepancy = lf[0] - 0.58 * ratio
            x += lf + [discrepancy]
            for cid in ("3", "8", "31"):
                ah = row["ah"].get(cid)
                x.append(ah[1] + 2.1 * (1 / (1 + ah[0]) - 1 / (1 + ah[2])) - lf[0] if ah else 0.0)
        features.append(x + form)
    return np.array(features, float), np.asarray(offsets, float) if offsets else None


def predict_models(spec, rows, hist):
    p = apply_fit(spec["form"], hist)
    for kind in ("both", "eu", "ah"):
        ids = [i for i, row in enumerate(rows) if mode(row) == kind]
        if ids:
            matches = [rows[i] for i in ids]
            x, offset = market_input(kind, matches, hist[ids])
            p[ids] = apply_fit(spec[kind], x, offset)
            if kind == "both" and "draw" in spec[kind]:
                from draw_model import calibrated

                p[ids] = calibrated(spec[kind]["draw"], p[ids], matches, hist[ids], offset)
    return p


def mode(row):
    if row.get("eu"):
        return "both" if row.get("ah") else "eu"
    return "ah" if row.get("ah") else "form"


def quality(row, features):
    ne, na = len(row.get("eu", {})), len(row.get("ah", {}))
    if ne >= 6 and na >= 3:
        return "双盘齐"
    if ne and na:
        return "初盘不足"
    if ne:
        return "仅欧赔"
    if na:
        return "仅亚盘"
    return "仅战绩" if features[13] >= 3 else "历史稀少"
