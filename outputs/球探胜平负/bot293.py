"""29.3 chooses the result. Independent 33 and 31.3 heads supply risk flags only."""
from datetime import datetime
import numpy as np
import bot11
import clean5
import top30
import pure30
import bot14
import bot152
from model import LABELS
import kernels293 as k

VERSION = "29.3"
INFO = "29.3 反向复核版。三项原始概率来自29代联合模型，29.3 按19滚动首选、球队实力及市场偏差作最终选择。"
DRAW_INFO = ("第33代选中低赔球队的对手时提示冷门，31.3 选平时提示平局。两项独立，不增加次选。"
             "平局优先表示正式首选为平局且原始最高项不是平局。")
RULE = bot152.RULE
assess = bot152.assess
COLUMNS = [*bot14.COLUMNS, "反向复核前首选", "反向复核改选", "变价配对公司数",
           "冷门风险模型", "冷门风险", "冷门方向", "33冷门概率",
           "平局风险模型", "平局风险", "31.3平局概率", "机会筛选规则", "模拟投入单位", *top30.COLUMNS, *pure30.COLUMNS]


FIXED_BOOKS = frozenset(clean5.BOOKS)
SCOPE = "固定五家初赔齐全（" + "、".join(clean5.BOOKS.values()) + "）"


def inputs(rows, x):
    d = {name: np.array([r[key] for r in rows]) for name,key in
         [('sid','sid'),('day','batch'),('at','at')]}
    d['info'] = np.array([[r[key] for key in ('league','home','away','lg')] for r in rows])
    d['x'] = np.asarray(x,dtype='f4')
    d['opening'] = k.m.old.matrix(rows)
    d['price'] = np.zeros_like(d['opening'])
    d['minutes'] = np.zeros(d['opening'].shape[:2],int)
    d['age'] = np.zeros_like(d['minutes'])
    for i,r in enumerate(rows):
        noon = datetime.fromisoformat(r['batch']+' 12:00')
        at = datetime.fromisoformat(r['at'])
        captured = datetime.fromisoformat(r['eu_fetched']).astimezone(k.m.ZONE).replace(tzinfo=None)
        if captured >= at or not 0 <= (at-noon).total_seconds() < 86400 or not FIXED_BOOKS.issubset(r['eu']):
            raise ValueError("不是有效的赛前五家欧赔输入")
        for code, opening in r['eu'].items():
            j = k.CODES.index(code)
            opened = datetime.fromisoformat(opening[3])
            if opened >= noon or opened > captured:
                raise ValueError("初赔超过预测时点")
            d['minutes'][i,j] = int((at-opened).total_seconds()/60)
            quote = r.get('pre',{}).get(code)
            if not quote or len(quote)!=4 or not quote[3]:
                continue
            seen = datetime.fromisoformat(quote[3])
            price = np.asarray(quote[:3],float)
            if not (opened <= seen <= captured and seen < noon and (noon-seen).total_seconds() <= 86400
                    and price.min()>1 and price.max()<=1000 and .93 <= (1/price).sum() <= 1.4):
                continue
            d['price'][i,j] = price
            d['age'][i,j] = int((noon-seen).total_seconds()/60)
    return d


def risks(fav, pick33, pick31):
    if fav in (0,2):
        cold = "是" if pick33 == 2-fav else "否"
    else:
        cold = "不适用"
    return cold, "是" if pick31 == 1 else "否"


def outcomes(rows, x, *, noon=False):
    d = inputs(rows,x)
    v = k.estimate(d,k.form_at(d))
    for i,r in enumerate(rows):
        fav = int(v['fav'][i])
        cold, draw = risks(fav, v['pick33'][i],v['pick31'][i])
        r.update(first293=int(v['first'][i]), prior19=int(v['prev'][i]), fav293=fav,
                 pairs293=int(v['pairs'][i]), cold33=cold, draw313=draw,
                 cold_side=LABELS[2-fav] if fav in (0,2) else "",
                 cold_prob=float(v['p33'][i,2-fav]) if fav in (0,2) else None,
                 draw_prob=float(v['p31'][i,1]), trained=k.weights()['trained'],
                 model_version=VERSION, outcome_version=VERSION, _x14=d['x'][i].tolist())
    return v['p']


def annotate(rows, policy):
    if not rows:
        return
    if any(r['model_version'] != VERSION or r['outcome_version'] != VERSION for r in rows):
        raise ValueError("不能混用不同赛果版本")
    first = np.array([r['first293'] for r in rows])
    bot11.annotate_choices(rows,policy,first)
    top30.attach(rows)
    pure30.attach(rows)
    for r in rows:
        fav = r['fav293']
        if r['favorite'] != (LABELS[fav] if fav>=0 else '并列'):
            raise ValueError("初赔项不一致")
        r['no_win'] = 1-r['probs'][fav] if fav in (0,2) else None
        r['loss'] = r['probs'][2-fav] if fav in (0,2) else None
        r['uncertain'] = bool(fav in (0,2) and r['first293']==fav and r['no_win']>=.5)


def columns(r):
    v = r['opportunity']
    return [*bot14.columns(r), LABELS[r['prior19']], "是" if r['prior19']!=r['first293'] else "否",
            r['pairs293'], "33",r['cold33'],r['cold_side'],
            "" if r['cold_prob'] is None else f"{r['cold_prob']:.2%}",
            "31.3",r['draw313'],f"{r['draw_prob']:.2%}",v.get("rule",""),v.get("units",""),*top30.columns(r),*pure30.columns(r)]


def risk_text(r):
    parts = []
    if r['cold33']=='是':
        parts.append(f"33 冷门风险 {r['cold_side']} {r['cold_prob']:.1%}")
    if r['draw313']=='是':
        parts.append(f"31.3 平局风险 {r['draw_prob']:.1%}")
    return " · ".join(parts)


def summary(rows):
    unique = [r for r in rows if r['fav293']>=0]
    return pure30.summary(rows) + top30.summary(rows) + (f"最低平均初赔唯一 {len(unique)} 场，29.3 首选与其不同 {sum(r['against'] for r in unique)} 场。"
            f"同向但低赔球队胜率未过半 {sum(r['uncertain'] for r in rows)} 场。"
            f"反向复核改选 {sum(r['first293']!=r['prior19'] for r in rows)} 场。"
            f"33 冷门风险 {sum(r['cold33']=='是' for r in rows)} 场，"
            f"31.3 平局风险 {sum(r['draw313']=='是' for r in rows)} 场，"
            f"同时提示 {sum(r['cold33']==r['draw313']=='是' for r in rows)} 场。")
