"""Batch selection for the balanced model. Never change the underlying pick."""
from collections import Counter, defaultdict
from itertools import accumulate
from datetime import datetime, timedelta
from math import ceil

LABELS = ('主胜','平局','客胜')
LEVELS = ('重点推荐','普通推荐','风险提示')
COLUMNS = ['推荐等级','分级建议','筛选说明']
ORDER = {name:i for i,name in enumerate(LEVELS)}
PAIR_RULES = {
    '重点推荐': (.70, .217, .378),
    '普通推荐': (.68, .229, .394),
}


def pair_thresholds(level, favorite_second):
    combined, nonfavorite, favorite = PAIR_RULES[level]
    minimum = favorite if favorite_second else nonfavorite
    kind = '低赔次选' if favorite_second else '非低赔次选'
    reason = f'{kind}至少{minimum:.1%}，两项合计至少{combined:.0%}'
    return combined, minimum, reason


def supplemental_pair(level, fav, pick, q):
    if level not in PAIR_RULES or fav not in (0,2):
        return None
    second = max((i for i in range(3) if i != pick), key=q.__getitem__)
    combined, minimum, reason = pair_thresholds(level, second == fav)
    if q[second] >= minimum and q[pick] + q[second] >= combined:
        return LABELS[pick]+'＋'+LABELS[second], reason
    return None


def valid_display_pair(level, action, reason, first, favorite, units):
    if level not in PAIR_RULES or favorite not in (LABELS[0],LABELS[2]) or not units:
        return False
    choices = (action or '').split('＋')
    if (len(choices) != 2 or choices[0] != first or first not in LABELS
            or choices[1] not in LABELS or choices[1] == first):
        return False
    pick,second = (LABELS.index(k) for k in choices)
    combined, minimum, expected = pair_thresholds(level, choices[1] == favorite)
    q = [v/1000 for v in units]
    # The report rounds original probabilities to tenths of a percent.
    return (reason == expected and q[second] + .001 >= minimum
            and q[pick] + q[second] + .001 >= combined
            and q[second] + .002 >= max(q[i] for i in range(3) if i != pick))

PROMOTION_RULES = {
    '重点推荐': (.54, .72, .05),
    '普通推荐': (.32, .78, .10),
    '风险提示': (0., .75, 1.),
}


def coverage_thresholds(level, favorite_second):
    first, combined, gap = PROMOTION_RULES[level]
    if level in PAIR_RULES:
        _, nonfavorite, favorite = PAIR_RULES[level]
    else:
        nonfavorite, favorite = .20, .34
    minimum = favorite if favorite_second else nonfavorite
    kind = '低赔次选' if favorite_second else '非低赔次选'
    details = f'{kind}至少{minimum:.1%}，两项合计至少{combined:.0%}'
    if level in PAIR_RULES:
        reason = f'双选晋级（首选至少{first:.0%}，{details}）'
    else:
        reason = f'风险双选覆盖（{details}）'
    return first, combined, minimum, gap, reason


def coverage_pair(fav, pick, q):
    if fav not in (0, 2):
        return None
    second = max((i for i in range(3) if i != pick), key=q.__getitem__)
    for level in LEVELS:
        first, combined, minimum, gap, reason = coverage_thresholds(level, second == fav)
        if (q[pick] >= first and q[pick]+q[second] >= combined
                and q[second] >= minimum and max(q)-q[pick] <= gap+1.e-10):
            return level, LABELS[pick]+'＋'+LABELS[second], reason
    return None


FOCUS_TRANSFER_REASON = '重点双选晋级排序转普通，'
ORDINARY_TRANSFER_REASON = '重点边界单选转普通，'
ORDINARY_HOLD_REASON = '风险单选补入（首选至少60%，落后最高概率不超过5个百分点）'
ORDINARY_REVIEW_REASON = '风险双选单选复核（首选至少60%，次选至多21%，落后最高概率不超过5个百分点）'



def valid_coverage_pair(level, action, reason, first, favorite, units):
    if level == LEVELS[1] and (reason or '').startswith(FOCUS_TRANSFER_REASON):
        level = LEVELS[0]
        reason = reason.removeprefix(FOCUS_TRANSFER_REASON)
    if level not in PROMOTION_RULES or favorite not in (LABELS[0], LABELS[2]) or units is None or len(units) != 3:
        return False
    choices = (action or '').split('＋')
    if (len(choices) != 2 or choices[0] != first or first not in LABELS
            or choices[1] not in LABELS or choices[1] == first):
        return False
    pick, second = (LABELS.index(k) for k in choices)
    minimum_first, combined, minimum_second, gap, expected = coverage_thresholds(level, choices[1] == favorite)
    q = [v/1000 for v in units]
    # Retain the original rounded-probability tolerance used by the archive.
    return (reason == expected and q[pick]+.001 >= minimum_first
            and q[second]+.001 >= minimum_second
            and q[pick]+q[second]+.001 >= combined
            and q[second]+.002 >= max(q[i] for i in range(3) if i != pick)
            and max(q)-q[pick] <= gap+.002)

def valid_ordinary_single(level, action, reason, first, favorite, units):
    if (level != LEVELS[1] or first not in LABELS or action != first
            or favorite not in (LABELS[0], LABELS[2]) or units is None or len(units) != 3):
        return False
    pick = LABELS.index(first)
    q = [v/1000 for v in units]
    if max(q)-q[pick] > .05+.002:
        return False
    if (reason or '').startswith(ORDINARY_TRANSFER_REASON):
        direction = '顺向单选' if first == favorite else '反向单选'
        return (reason == ORDINARY_TRANSFER_REASON+direction
                and .49-.001 <= q[pick] <= .76+.001)
    if q[pick]+.001 < .60:
        return False
    if reason == ORDINARY_HOLD_REASON:
        return True
    if reason != ORDINARY_REVIEW_REASON:
        return False
    second = max((i for i in range(3) if i!=pick),key=q.__getitem__)
    _, combined, minimum, _, _ = coverage_thresholds(LEVELS[2], LABELS[second]==favorite)
    return (q[second] <= .21+.001 and q[second]+.001 >= minimum
            and q[pick]+q[second]+.001 >= combined)


def adjust_ordinary(singles):
    batches = defaultdict(list)
    for r,fav,pick,q in singles:
        day = (datetime.fromisoformat(r['at'])-timedelta(hours=12)).date()
        batches[day].append((r,fav,pick,q))
    focus,ordinary,risk = LEVELS
    for group in batches.values():
        original = [item for item in group if item[0]['tier'][0]==focus]
        single = [item for item in original if '＋' not in item[0]['tier'][1]]
        doubles = len(original)-len(single)
        capacity = min(len(single)//4,max(0,len(original)-ceil(doubles/.30-1e-9)),max(0,len(single)-1))
        eligible = sorted((item for item in single if .49<=item[3][item[2]]<=.76),
                          key=lambda item:(item[3][item[2]],int(item[0]['sid'])))
        for r,fav,pick,q in eligible[:capacity]:
            _,action,reason = r['tier']
            r['tier'] = (ordinary,action,ORDINARY_TRANSFER_REASON+reason)
        for r,fav,pick,q in group:
            if (r['tier'][:2]==(risk,'暂不推荐') and fav in (0,2) and q[pick]>=.60
                    and max(q)-q[pick]<=.05+1e-10):
                r['tier'] = (ordinary,r['balanced'],ORDINARY_HOLD_REASON)
        normal = [r for r,fav,pick,q in group if r['tier'][0]==ordinary]
        normal_doubles = sum('＋' in r['tier'][1] for r in normal)
        needed = max(0,ceil(normal_doubles/.65-len(normal)-1e-9))
        if not needed:
            continue
        candidates = []
        for r,fav,pick,q in group:
            if (r['tier'][0]!=risk or not r['tier'][2].startswith('风险双选覆盖（')
                    or fav not in (0,2)):
                continue
            second = max(q[i] for i in range(3) if i!=pick)
            if q[pick]>=.60 and second<=.21 and max(q)-q[pick]<=.05+1e-10:
                candidates.append((r,pick,q[pick],second))
        candidates.sort(key=lambda item:(-item[2],item[3],int(item[0]['sid'])))
        for r,pick,_,_ in candidates[:needed]:
            r['tier'] = (ordinary,LABELS[pick],ORDINARY_REVIEW_REASON)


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
    singles = []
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
            singles.append((r,fav,pick,q))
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
    original_focus = Counter()
    original_focus_pairs = Counter()
    focus_additions = defaultdict(list)
    for r,fav,pick,q in singles:
        level = r['tier'][0]
        day = (datetime.fromisoformat(r['at'])-timedelta(hours=12)).date()
        paired = supplemental_pair(level,fav,pick,q)
        if level == LEVELS[0]:
            original_focus[day] += 1
            original_focus_pairs[day] += bool(paired)
        if paired:
            r['tier'] = (level,*paired)
        elif r['tier'][:2] == (LEVELS[2], '暂不推荐'):
            covered = coverage_pair(fav, pick, q)
            if covered:
                r['tier'] = covered
                if covered[0] == LEVELS[0]:
                    second = max(q[i] for i in range(3) if i != pick)
                    focus_additions[day].append((r,q[pick],q[pick]+second))
    for day, additions in focus_additions.items():
        # With x additional doubles, (old doubles + x)/(old focus total + x) <= 30%.
        capacity = max(0,(3*original_focus[day]-10*original_focus_pairs[day])//7)
        ranked = sorted((item for item in additions if item[1]>=.56),
                        key=lambda item:(-item[2],int(item[0]['sid'])))
        retain = {r['sid'] for r,_,_ in ranked[:capacity]}
        for r,_,_ in additions:
            if r['sid'] not in retain:
                _,action,reason = r['tier']
                r['tier'] = (LEVELS[1],action,FOCUS_TRANSFER_REASON+reason)
    adjust_ordinary(singles)
    return rows

def ordered(rows):
    return sorted(rows,key=lambda r:(ORDER[r['tier'][0]],r['at'],int(r['sid'])))

def summary(tiers):
    items = list(tiers)
    c = Counter(t[0] for t in items)
    d = Counter(t[0] for t in items if '＋' in t[1])
    sections = [f'{key} {c[key]} 场（单选 {c[key]-d[key]} 场、双选 {d[key]} 场）'
                for key in LEVELS[:2]]
    risk = LEVELS[2]
    hold = sum(t[0]==risk and t[1]=='暂不推荐' for t in items)
    single = c[risk]-d[risk]-hold
    risk_single = f'单选 {single} 场、' if single else ''
    sections.append(f'{risk} {c[risk]} 场（{risk_single}双选 {d[risk]} 场、暂不推荐 {hold} 场）')
    return '，'.join(sections)+'。'

def advice(tier):
    name,action,reason=tier
    return name+' · '+('双选 ' if '＋' in action else '')+action+'（'+reason+'）'
