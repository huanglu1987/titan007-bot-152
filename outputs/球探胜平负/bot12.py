"""十二代。只从赛程白名单和过去已完场的比赛构造正式概率。"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from types import FunctionType
import json

import numpy as np
import xgboost as xgb

import context_form
import model

VERSION = '12.0'
ROOT = Path(__file__).resolve().parent.parent / '十二代独立预测'
WEIGHTS = ROOT / '权重'
LAG = 32
FIELDS = ('at', 'lg', 'home', 'away', 'neutral', 'major')
INFO = ('十二代按过往战绩、攻防、休息时间、交锋及赛事表现预测赛果和进球数，不用历史赔率。'
        '本场欧赔只用于入选、比较和双选资格，本场盘口和成交不进入正式概率或首选。')
DRAW_INFO = '平局概率至少 28% 且距最高项不超过 12 个百分点时优先选平。原始概率不变。'


def _lagged(fn):
    # 复用已封存的旧版特征算法，隔离时差常量，避免影响同进程内的旧版对照。
    return FunctionType(fn.__code__, dict(fn.__globals__, LAG_H=LAG), fn.__name__)


basic = _lagged(model.history_features)
context = _lagged(context_form.context_features)


def fixtures(rows):
    return [{k: r[k] for k in FIELDS} for r in rows]


def matrix(history, rows):
    targets = fixtures(rows)
    h, c = basic(history, targets), context(history, targets)
    return np.column_stack((h, c)).astype('f4')


def combine(outcome, mu):
    # 两队常规时间进球数独立泊松分布。尾部截断后逐行归一。
    mass = np.ones((len(mu), 2, 24))
    mass[:, :, 0] = np.exp(-mu)
    for g in range(1, mass.shape[2]):
        mass[:, :, g] = mass[:, :, g-1] * mu / g
    h, a = mass[:, 0], mass[:, 1]
    win = (h[:, 1:]*a.cumsum(1)[:, :-1]).sum(1)
    loss = (a[:, 1:]*h.cumsum(1)[:, :-1]).sum(1)
    goals = np.column_stack((win, (h*a).sum(1), loss))
    goals /= goals.sum(axis=1, keepdims=True)
    p = .6*outcome + .4*goals
    return p/p.sum(axis=1, keepdims=True)


def first(p):
    best = p.argmax(axis=1)
    draw = (p[:, 1] >= .28) & (p.max(axis=1)-p[:, 1] <= .12 + 1e-12)
    return np.where(draw, 1, best)


@lru_cache(maxsize=1)
def load():
    meta = json.loads((WEIGHTS/'锁定.json').read_text())
    boosters = []
    if meta['version'] != VERSION or meta['lag'] != LAG or tuple(meta['fields']) != FIELDS:
        raise ValueError('十二代模型版本或特征不符')
    for k in ('outcome', 'home', 'away'):
        record = meta['weights'][k]
        path = WEIGHTS/record['file']
        if sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError('十二代权重核对失败')
        booster = xgb.Booster()
        booster.load_model(path)
        booster.set_param({'nthread': 2})
        boosters.append(booster)
    return boosters, meta


def predict(history, rows):
    return from_matrix(matrix(history, rows))


def from_matrix(x):
    b, meta = load()
    outcome, h, a = [m.inplace_predict(x).astype(float) for m in b]
    p = combine(outcome, np.column_stack((h, a)))
    return p, first(p), meta['trained']


def annotate(rows, policy, *, version=VERSION):
    from bot11 import annotate_choices
    if not rows:
        return
    if any(r.get('model_version') != version for r in rows):
        raise ValueError('拒绝混入其他版本的预测')
    p = np.asarray([r['probs'] for r in rows])
    picks = first(p)
    if not np.array_equal(picks, [r['first12'] for r in rows]):
        raise ValueError('首选与十二代独立输出不符')
    annotate_choices(rows, policy, picks)
    for r in rows:
        fav = r['favorite']
        low = model.LABELS.index(fav) if fav in ('主胜', '客胜') else None
        r['no_win'] = 1-r['probs'][low] if low is not None else None
        r['loss'] = r['probs'][2-low] if low is not None else None
        r['uncertain'] = low is not None and r['pick'] == fav and r['no_win'] >= .5


def summary(rows):
    valid = [r for r in rows if r['favorite'] != '并列']
    different = sum(r['against'] for r in valid)
    uncertain = sum(r['uncertain'] for r in rows)
    return (f'有唯一最低初赔 {len(valid)} 场，十二代首选与其不同 {different} 场。'
            f'与低赔球队同向但胜率未过半 {uncertain} 场。')
