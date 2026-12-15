"""战绩的补充特征。当前比赛的赔率、赛果均不参与。"""

import math
from collections import defaultdict, deque

import numpy as np
from model import LAG_H, hour

NAMES = [
    "联赛调整实力差",
    "联赛调整实力差绝对值",
    "主客场专项实力差",
    "主客场专项实力差绝对值",
    "对手调整近况差",
    "对手调整近况总和",
    "对手强度差",
    "净胜预期偏差",
    "进攻超预期差",
    "近期平局率之和",
    "近期小比分率之和",
    "近期零封与被零封差",
    "近期失球差",
    "同赛事短休差",
    "14天内场次差",
    "28天内场次差",
    "主队密集",
    "客队密集",
    "近期联赛主场优势",
    "近期联赛平局率",
    "近期联赛平均进球",
    "交手平局率",
    "交手优势加权",
    "主队连续不胜",
    "客队连续不胜",
    "短长实力差",
    "短期强弱差绝对值",
    "净胜波动差",
    "主队进攻对客队防守",
    "客队进攻对主队防守",
    "两队场次可信度",
    "实力差置信度",
]


class State:
    __slots__ = ("conceded", "dry", "events", "last", "latest", "rating", "scored", "speed", "total", "venue")

    def __init__(self):
        self.rating = self.speed = 0.0
        self.venue = [0.0, 0.0]
        self.last = None
        self.total = self.dry = 0
        self.latest = np.zeros(8)
        self.events = deque(maxlen=12)
        self.conceded = self.scored = 1.34

    def ratings(self, t, side):
        decay = math.exp(-max(0, t - (self.last or t) - 30 * 24) / (24 * 440))
        return self.rating * decay, self.speed * decay**2, self.venue[side] * decay

    def update(self, t, role, gf, ga, expected, gdiff, opp, mu):
        long, short, venue = self.ratings(t, role)
        result = float(gf > ga) + 0.5 * int(gf == ga)
        residual = result - expected
        gd = max(-5, min(5, gf - ga))
        surprise = max(-4, min(4, gd - gdiff))
        inc = 0.55 * residual + 0.45 * surprise / 3
        self.rating = long + 0.30 * inc
        self.speed = short + 0.78 * inc
        self.venue[role] = 0.96 * venue + 0.45 * inc
        self.total += 1
        self.events.append(t)
        if self.last and t - self.last > 180 * 24:
            self.latest *= 0.2
            self.dry = 0
        self.last = t
        self.dry = 0 if gf > ga else min(7, self.dry + 1)
        self.latest = 0.78 * self.latest + 0.22 * np.array(
            [
                residual,
                opp,
                surprise,
                min(5, gf) - mu,
                int(gf == ga),
                int(gf + ga <= 2),
                int(ga == 0) - int(gf == 0),
                abs(surprise),
            ]
        )
        self.scored = 0.91 * self.scored + 0.09 * min(gf, 5)
        self.conceded = 0.91 * self.conceded + 0.09 * min(ga, 5)

    def schedule(self, t):
        return (
            max(0, 5 - (t - (self.last if self.last else t - 336)) / 24),
            sum(v > t - 336 for v in self.events),
            sum(v > t - 672 for v in self.events),
        )


def context_features(history, targets):
    teams = defaultdict(State)
    competitions = defaultdict(lambda: [0.12, 0.25, 2.7])
    pairs = defaultdict(lambda: [0, 0, 0, 0])

    def state(r, tm):
        lg, h, a = r["lg"], r["home"], r["away"]
        x, y = teams[lg, h], teams[lg, a]
        hx, sx, vx = x.ratings(tm, 0)
        hy, sy, vy = y.ratings(tm, 1)
        comp = competitions[lg]
        return x, y, hx, hy, sx - sy, vx - vy, comp, pairs[lg, min(h, a), max(h, a)], 1 if h < a else -1

    it = iter(history)
    r = next(it, None)
    rt = hour(r["at"]) if r else math.inf
    out = np.empty((len(targets), len(NAMES)), float)
    last = -math.inf
    for i, row in enumerate(targets):
        t = hour(row["at"])
        if t < last:
            raise ValueError("赛程未按时间排序")
        last = t
        while rt <= t - LAG_H:
            x, y, h, a, s, v, lg, p, sign = state(r, rt)
            diff = h - a + 0.22 * v + (1 - r["neutral"]) * max(-0.2, min(0.65, lg[0] * 2.05))
            expectation = 1 / (1 + math.exp(-diff))
            gd = (expectation - 0.5) * 4.5
            gf, ga = r["hg"], r["ag"]
            x.update(rt, 0, gf, ga, expectation, gd, a, lg[2] / 2 + gd / 2)
            y.update(rt, 1, ga, gf, 1 - expectation, -gd, h, lg[2] / 2 - gd / 2)
            outcome = int(gf > ga) - int(gf < ga)
            lg[0] = 0.994 * lg[0] + 0.006 * outcome
            lg[1] = 0.994 * lg[1] + 0.006 * int(gf == ga)
            lg[2] = 0.994 * lg[2] + 0.006 * min(gf + ga, 9)
            decay = math.exp(-(rt - p[3]) / (24 * 430))
            p[:] = [decay * p[0] + 1, decay * p[1] + int(gf == ga), decay * p[2] + outcome * sign, rt]
            r = next(it, None)
            rt = hour(r["at"]) if r else math.inf
        x, y, h, a, s, v, lg, p, sign = state(row, t)
        dx = x.latest - y.latest
        sm = x.latest + y.latest
        rx, x14, x28 = x.schedule(t)
        ry, y14, y28 = y.schedule(t)
        w = min(x.total, y.total, 50)
        ph = math.exp(-(t - p[3]) / (24 * 430))
        out[i] = [
            h - a,
            abs(h - a),
            v,
            abs(v),
            dx[0],
            sm[0],
            dx[1],
            dx[2],
            dx[3],
            sm[4],
            sm[5],
            dx[6],
            x.conceded - y.conceded,
            rx - ry,
            x14 - y14,
            x28 - y28,
            rx,
            ry,
            *lg,
            (p[1] * ph + 0.75) / (p[0] * ph + 3),
            sign * p[2] * ph / (p[0] * ph + 3),
            x.dry,
            y.dry,
            s - (h - a),
            abs(s),
            dx[7],
            x.scored + y.conceded,
            y.scored + x.conceded,
            w,
            abs(h - a) * min(w / 20, 1),
        ]
    return out
