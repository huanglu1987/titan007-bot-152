"""Batch selection for the balanced model. Never change the underlying pick."""
from collections import Counter, defaultdict
from itertools import accumulate
from datetime import datetime, timedelta

LABELS = ('主胜','平局','客胜')
LEVELS = ('重点推荐','普通推荐','风险提示')
COLUMNS = ['推荐等级','分级建议','筛选说明']
ORDER = {name:i for i,name in enumerate(LEVELS)}

def select(items, mean, gap):
    # For each size, take the best feasible prefix from each side.
    ranked = sorted((v for v in items if v[2] <= gap + 1e-12), key=lambda v:-v[1])
    fav = [v for v in ranked if v[3]]
    alt = [v for v in ranked if not v[3]]
    a = list(accumulate((v[1] for v in fav), initial=0.))
    b = list(accumulate((v[1] for v in alt), initial=0.))
    n = 0
    best = (0,0)
    for size,row in enumerate(ranked,1):
        n += int(row[3])
        nf = min(n,7*size//10)
        na = size-nf
        if na<len(b) and a[nf]+b[na]+1e-12>=mean*size:
            best = nf,na
    return {v[0] for v in fav[:best[0]]+alt[:best[1]]}

def assign(rows):
    batches = defaultdict(list)
    candidates = []
    for r in rows:
        if 'tierInput' in r:
            fav,*q = r['tierInput']
        else:
            prices = r.get('market_avgs') or []
            fav = prices.index(min(prices)) if len(prices)==3 and prices.count(min(prices))==1 else -1
            q = [float(v.rstrip('%'))/100 for v in r['fusionBal']]
        pick = LABELS.index(r['balanced'])
        if fav not in (0,2):
            r['tier'] = (LEVELS[2],'暂不推荐','无唯一低赔球队')
        elif pick!=fav and q[fav]<=.35:
            r['tier'] = (LEVELS[2],'＋'.join(v for i,v in enumerate(LABELS) if i!=fav),'低赔方不胜概率至少65%')
        else:
            day = (datetime.fromisoformat(r['at'])-timedelta(hours=12)).date()
            batches[day].append((r,q[pick],max(q)-q[pick],pick==fav))
            if pick!=fav and q[fav]<=.37:
                candidates.append((r,fav))
    for group in batches.values():
        group.sort(key=lambda z:(z[0]['at'],int(z[0]['sid'])))
        values = [(r['sid'],q,g,h) for r,q,g,h in group]
        focus = select(values,.55,.05)
        wide = select(values,.57,.10)
        for r,q,g,h in group:
            sid = r['sid']
            if sid in focus or sid in wide:
                r['tier'] = (LEVELS[0 if sid in focus else 1],r['balanced'],'顺向单选' if h else '反向单选')
            else:
                r['tier'] = (LEVELS[2],'暂不推荐','首选落后超过10个百分点' if g>.10 else '未入选本批单选')
    # Freeze the original selections before extending double coverage.
    for r,fav in candidates:
        if r['tier'][0]!=LEVELS[0]:
            source = '普通推荐' if r['tier'][0]==LEVELS[1] else '暂不推荐'
            r['tier'] = (LEVELS[2],'＋'.join(v for i,v in enumerate(LABELS) if i!=fav),
                         '低赔方不胜概率至少63%（原'+source+'）')
    return rows

def ordered(rows):
    return sorted(rows,key=lambda r:(ORDER[r['tier'][0]],r['at'],int(r['sid'])))

def summary(tiers):
    items = list(tiers)
    c = Counter(t[0] for t in items)
    d = sum('＋' in t[1] for t in items)
    return '，'.join(f'{key} {c[key]} 场' for key in LEVELS)+f'（双选 {d} 场，暂不推荐 {c[LEVELS[2]]-d} 场）。'

def advice(tier):
    name,action,reason=tier
    return name+' · '+('双选 ' if '＋' in action else '')+action+'（'+reason+'）'
