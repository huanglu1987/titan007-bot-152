"""Equal-count double-selection swaps in the expanded disagreement scope."""
from collections import defaultdict
from datetime import datetime, timedelta
import math
import numpy as np
import divergence45 as d

VERSION = '中等范围等额双选调换版'
START = d.START
LABELS = d.LABELS
THRESHOLD = .05
ACTIVE = '已调换'
COLUMNS = ['调换45版本','调换45状态','调换45分组','调换45原建议','调换45原说明',
           '调换45配对编号','调换45调整','调换45预计优势','调换45备选方向',
           '调换45主胜概率','调换45平局概率','调换45客胜概率','调换45边际概率']


def group(first, first29, pure, top, backup, scores):
    if first not in LABELS or any(v not in LABELS for v in (first29,pure,top)) or top==first:
        return None
    support=int(first29==first)+int(pure==first)
    if support==0:return None
    if backup in LABELS:
        if backup==top:return None
        if backup!=first:return '一支持·真实排除' if support==1 else None
        return '两支持·交叉保留' if support==2 else None
    if backup:return None
    try:
        scores=d.normalized(scores)
    except (ValueError,TypeError):
        return None
    runner=max((k for k in LABELS if k!=top),key=lambda k:scores[LABELS.index(k)])
    if runner==first:return '两支持·交叉保留' if support==2 else None
    return ('两支持' if support==2 else '一支持')+'·得分排除'


def scope(row):
    first=row.get('balanced')
    t=row.get('top30') or {}
    pure=row.get('pure30') or {}
    level,action,_=row['tier']
    if not d.group_for(level,action) or first not in action.split('＋') or d.target(row):
        return None
    return group(first,row.get('pick'),pure.get('pick'),t.get('pick'),t.get('backup'),t.get('scores'))


def day(at):
    return (datetime.fromisoformat(at)-timedelta(hours=12)).date()


def apply(rows, predictor=None):
    candidates=[]
    before=sum('＋' in r['tier'][1] for r in rows)
    for r in rows:
        r['swap45']={}
        g=scope(r)
        if not g:continue
        r['swap45'].update(zip(COLUMNS[:5],[VERSION,'候选未调换',g,r['tier'][1],r['tier'][2]]))
        candidates.append(r)
    if not candidates:return
    try:
        roles,prob,_,_=(predictor or d.predict_rows)(candidates)
        if roles.shape!=(len(candidates),3) or prob.shape!=roles.shape or not np.isfinite(prob).all() or np.any(prob<0) or not np.allclose(prob.sum(1),1):
            raise ValueError('调换45专项概率异常')
        batches=defaultdict(lambda: [[],[]])
        for r,axes,q in zip(candidates,roles,prob,strict=True):
            if set(axes)!=set(range(3)) or LABELS[axes[0]]!=r['balanced']:
                raise ValueError('调换45专项方向异常')
            spec=r['swap45']
            old=spec['调换45原建议']
            isdouble='＋' in old
            alt=next(v for v in old.split('＋') if v!=r['balanced']) if isdouble else LABELS[axes[1]]
            displayed=np.empty(3);displayed[axes]=q
            marginal=float(displayed[LABELS.index(alt)])
            spec.update(zip(COLUMNS[8:], [alt,*[f'{v:.8f}' for v in displayed],f'{marginal:.8f}']))
            batches[day(r['at'])][int(isdouble)].append((marginal,int(r['sid']),r))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError,IndexError) as exc:
        for r in candidates:
            spec=r['swap45']
            r['swap45']={k:spec[k] for k in COLUMNS[:5]}
            r['swap45']['调换45状态']='计算待核'
        print('调换45专项计算待核，保留原建议：'+type(exc).__name__)
        return
    for batch,(single,double) in sorted(batches.items()):
        single.sort(key=lambda x:(-x[0],x[1]))
        double.sort(key=lambda x:(x[0],x[1]))
        for (gain,sid,s),(loss,did,r) in zip(single,double):
            advantage=gain-loss
            if advantage<THRESHOLD:break
            pair=f'{batch}/{sid}/{did}'
            for row,adjust in ((s,'升双选'),(r,'降单选')):
                spec=row['swap45'];first=row['balanced']
                action=first+'＋'+spec['调换45备选方向'] if adjust=='升双选' else first
                spec.update({'调换45状态':ACTIVE,'调换45配对编号':pair,
                             '调换45调整':adjust,'调换45预计优势':f'{advantage:.8f}'})
                row['tier']=(row['tier'][0],action,VERSION+'（'+adjust+'）')
    if sum('＋' in r['tier'][1] for r in rows)!=before:
        raise ValueError('等额双选数量异常')


def columns(row):
    return [row.get('swap45',{}).get(k,'') for k in COLUMNS]


def metadata(r):
    if r.get('调换45状态')!=ACTIVE:return None
    if r.get('调换45版本')!=VERSION or d.target_csv(r):
        raise ValueError('调换45范围异常')
    return dict(version=VERSION,group=r['调换45分组'],old=r['调换45原建议'],
                action=r['分级建议'],pair=r['调换45配对编号'],adjust=r['调换45调整'])


def verify(r):
    spec=r.get('调换45版本')
    if not spec:return
    state=r.get('调换45状态')
    if spec!=VERSION or state not in (ACTIVE,'候选未调换','计算待核') or d.target_csv(r):
        raise ValueError('调换45范围或状态异常')
    first=r['均衡版首选'];old=r['调换45原建议']
    expected=group(first,r['首选'],r['纯初赔首选'],r['双重匹配Top30首选'],
                   r['Top30次选'],r['Top30综合得分'])
    actual=r['调换45分组']
    if expected!=actual:
        # A displayed tie may conceal the ordering of unrounded scores.
        top=r['双重匹配Top30首选'];scores=r['Top30综合得分'].split('/')
        others=[k for k in LABELS if k!=top]
        alternatives=set()
        if not r['Top30次选'] and top in LABELS and top!=first and len(scores)==3:
            if scores[LABELS.index(others[0])]==scores[LABELS.index(others[1])]:
                for runner in others:
                    alternatives.add(group(first,r['首选'],r['纯初赔首选'],top,'',
                                           [1 if k==runner else 0 for k in LABELS]))
        if not actual or actual not in alternatives:raise ValueError('调换45分组异常')
    if not d.group_for(r['推荐等级'],old) or first not in old.split('＋'):
        raise ValueError('调换45原建议异常')
    if state=='计算待核':
        if any(r.get(k) for k in COLUMNS[5:]):raise ValueError('待核字段异常')
    else:
        q=[float(r[k]) for k in COLUMNS[9:12]]
        alt=r['调换45备选方向'];v=float(r['调换45边际概率'])
        if (alt not in LABELS or alt==first or not all(math.isfinite(x) and 0<=x<=1 for x in q)
                or abs(sum(q)-1)>1e-6 or abs(v-q[LABELS.index(alt)])>1e-7):
            raise ValueError('调换45概率异常')
        if '＋' in old:
            if set(old.split('＋'))!={first,alt}:raise ValueError('降单选方向异常')
        else:
            bp={k:float(r['均衡版'+k+'概率'].rstrip('%')) for k in LABELS}
            if bp[alt]+.10001<max(bp[k] for k in LABELS if k!=first):
                raise ValueError('升双选备选非最高均衡概率')
    if state!=ACTIVE:
        if r['分级建议']!=old or r['筛选说明']!=r['调换45原说明'] or any(r.get(k) for k in COLUMNS[5:8]):
            raise ValueError('候选原建议异常')
        return
    adjusting=r['调换45调整']
    if adjusting=='升双选' and old==first:
        action=first+'＋'+r['调换45备选方向']
    elif adjusting=='降单选' and '＋' in old:
        action=first
    else:raise ValueError('调换45方向异常')
    if r['分级建议']!=action or r['筛选说明']!=VERSION+'（'+adjusting+'）':
        raise ValueError('调换45最终建议异常')


def validate_batch(rows):
    pairs=defaultdict(list)
    for r in rows:
        verify(r)
        if metadata(r):pairs[r['调换45配对编号']].append(r)
    for key,items in pairs.items():
        up=[r for r in items if r['调换45调整']=='升双选']
        down=[r for r in items if r['调换45调整']=='降单选']
        if len(up)!=1 or len(down)!=1:raise ValueError('等额调换缺少对应场次')
        a,b=up[0],down[0]
        batch=day(a['开赛时间(北京)'])
        gap=float(a['调换45边际概率'])-float(b['调换45边际概率'])
        if (batch!=day(b['开赛时间(北京)']) or key!=f"{batch}/{a['比赛ID']}/{b['比赛ID']}"
                or gap<THRESHOLD-1e-7 or any(abs(float(r['调换45预计优势'])-gap)>1e-7 for r in items)):
            raise ValueError('等额调换配对或优势异常')


def report_stats(rows):
    if not rows or '调换45版本' not in rows[0]:return None
    candidates=[r for r in rows if r.get('调换45版本')]
    active=[r for r in candidates if r.get('调换45状态')==ACTIVE]
    final=sum('＋' in r.get('分级建议','') for r in rows)
    original=sum('＋' in (r.get('调换45原建议') or r.get('分级建议','')) for r in rows)
    if original!=final:raise ValueError('等额调换双选总量不符')
    return dict(version=VERSION,candidates=len(candidates),pairs=len(active)//2,
                promoted=sum(r.get('调换45调整')=='升双选' for r in active),
                demoted=sum(r.get('调换45调整')=='降单选' for r in active),
                before=original,after=final,pending=sum(r.get('调换45状态')=='计算待核' for r in candidates))


def report_line(s):
    return (f"{VERSION}：新增适用 {s['candidates']} 场，完成 {s['pairs']} 对等额调换"
            f"（升双选 {s['promoted']} 场、降单选 {s['demoted']} 场），"
            f"全批双选 {s['before']}→{s['after']} 场，计算待核 {s['pending']} 场。")
