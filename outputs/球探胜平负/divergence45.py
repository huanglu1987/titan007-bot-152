"""Frozen 分级额度保护45 inference and scoped recommendation allocation."""
from collections import defaultdict
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
import math

import numpy as np
from scipy.special import expit, softmax

LABELS = ('主胜', '平局', '客胜')
VERSION = '分级额度保护45'
START = date(2026, 12, 31)
MANUAL_START = date(2026, 12, 30)
GROUPS = ('重点普通', '风险双选')
COLUMNS = [
    '分歧45版本', '分歧45状态', '分歧45原建议', '分歧45原说明', '分歧45组别',
    '分歧45主胜概率', '分歧45平局概率', '分歧45客胜概率',
    '分歧45反向优势', '分歧45反向支持数', '分歧45期前配额', '分歧45期后配额',
    '分歧45额度来源'
]
ACTIVE = '已应用'
REASONS = {
    'single': VERSION + '（单选保留原方向）',
    'keep': VERSION + '（保留原方向＋最高均衡备选）',
    'reverse': VERSION + '（Top30反向双选，专项优势至少5个百分点且至少两项支持）',
}
ZERO = (0, 0, 0, 0)



def role_features(bal, market, top, pure, strong, rec, fav, first29, topfirst,
                  purefirst, second, low, target, eligible, strong_empty):
    n = len(bal)
    i = np.arange(n)
    raw = bal.copy()
    raw[i, rec] = -1
    best = raw.argmax(1)
    roles = np.c_[rec, best, 3-rec-best]
    bal, market, top, pure, strong = [v[i[:, None], roles] for v in (bal, market, top, pure, strong)]
    fav, a29, apure, atop, sec = [roles == v[:, None] for v in (fav, first29, purefirst, topfirst, second)]
    base = (bal + market) / 2
    role = np.eye(3)[np.broadcast_to(np.arange(3), (n, 3))]
    ft = np.stack([bal-market, top-base, pure-base, strong-base, fav, a29, apure, atop, sec, roles==1], axis=2)
    feature = np.concatenate([ft, role, ft[:, :, :8]*target[:, None, None]], axis=2)
    flat0 = np.c_[bal, market, top, pure, strong, fav, a29, apure, atop, sec, roles==1, roles==0, roles==2,
                  strong_empty, target, np.clip(low,1,7), second>=0, eligible]
    flat = np.c_[flat0, bal[:,0]-bal[:,1], top[:,2]-top[:,0], pure[:,2]-pure[:,0],
                 market[:,2]-market[:,0], strong[:,2]-strong[:,0]]
    return roles, base, feature, flat


def market_features(market, neutral):
    return np.c_[np.log(market.clip(.001)), market, np.abs(market[:,0]-market[:,2]), neutral]


@lru_cache(maxsize=1)
def weights():
    with np.load(Path(__file__).with_name('divergence45.npz'), allow_pickle=False) as f:
        return dict(f)


def logit(x,w,key):
    s = (x-w[key+'_mean'])/w[key+'_scale']
    v = s @ w[key+'_coef'].T + w[key+'_intercept']
    if v.shape[1] == 1:
        q = expit(v[:,0])
        return np.c_[1-q,q]
    return softmax(v, axis=1)


def tree_probability(x,w):
    n = len(x)
    i = np.arange(n)
    v = np.broadcast_to(w['tree_base'], (n,3)).copy()
    for k in range(int(w['tree_count'])):
        nodes = w[f'tree_{k}']
        idx = np.zeros(n,dtype=int)
        while not nodes['is_leaf'][idx].all():
            feature=nodes['feature_idx'][idx]
            value=x[i,feature]
            left=value<=nodes['num_threshold'][idx]
            left=np.where(np.isnan(value),nodes['missing_go_to_left'][idx],left)
            nxt=np.where(left,nodes['left'][idx],nodes['right'][idx])
            idx=np.where(nodes['is_leaf'][idx],idx,nxt)
        v[:,k%3]+=nodes['value'][idx]
    return softmax(v,axis=1)


def predict_arrays(bal,market,top,pure,strong,rec,fav,first29,topfirst,purefirst,
                   second,low,target,eligible,strong_empty,neutral,w=None):
    w=weights() if w is None else w
    roles,base,feature,flat=role_features(bal,market,top,pure,strong,rec,fav,first29,topfirst,purefirst,
                                          second,low,target,eligible,strong_empty)
    x=np.clip((feature-w['offset_mean'])/w['offset_scale'],-5,5)
    off=softmax(np.log(base.clip(.001))+x@w['offset_coef'],axis=1)
    pB=logit(flat,w,'condB')[:,1]
    pC=logit(flat,w,'condC')[:,1]
    cond=np.c_[(1-pB)*(1-pC),pB,(1-pB)*pC]
    lr=logit(flat,w,'lr')
    tree=tree_probability(flat,w)
    prob=.25*off+.25*cond+.25*tree+.25*base
    marketprob=logit(market_features(market,neutral),w,'market')
    marketprob=marketprob[np.arange(len(market))[:,None],roles]
    support=sum((q[:,2]>q[:,0]).astype(int) for q in (cond,lr,prob))
    return roles,prob,marketprob,support


def target(row):
    r=row.get('balanced')
    top=row.get('top30') or {}
    pure=row.get('pure30') or {}
    return r in LABELS and row.get('pick')==pure.get('pick')==r and {top.get('pick'),top.get('backup')}==set(LABELS)-{r}


def target_csv(row):
    r=row.get('均衡版首选')
    return r in LABELS and row.get('首选')==row.get('纯初赔首选')==r and {
        row.get('双重匹配Top30首选'),row.get('Top30次选')}==set(LABELS)-{r}


def group_for(level,action):
    if level in ('重点推荐','普通推荐') and (action in LABELS or '＋' in action):
        return GROUPS[0]
    if level=='风险提示' and '＋' in action:return GROUPS[1]
    return None


def normalized(values):
    if isinstance(values,str):values=values.split('/')
    a=np.asarray(values,dtype=float)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.any(a<0) or a.sum()<=0:
        raise ValueError('分歧45输入概率无效')
    return a/a.sum()


def predict_rows(rows):
    import final57
    cols={k:[] for k in ('bal','market','top','pure','strong','rec','fav','first29','topfirst','purefirst',
                         'second','low','target','eligible','strong_empty','neutral')}
    for r in rows:
        day=(datetime.fromisoformat(r['at'])-timedelta(hours=12)).date().isoformat()
        opening,pre,age=final57.inputs(dict(r,day=day))
        _,mid,_,fav,low=final57.markets(opening[None],pre[None],age[None])
        t=r['top30'];u=r['pure30'];strong=np.asarray(t['strong_counts'].split('/'),float)
        empty=strong.sum()==0
        values=dict(bal=normalized(r['tierInput'][1:]),market=mid[0],top=normalized(t['scores']),
                    pure=normalized(u['counts']),strong=normalized(np.ones(3) if empty else strong),
                    rec=LABELS.index(r['balanced']),fav=int(fav[0]),first29=LABELS.index(r['pick']),
                    topfirst=LABELS.index(t['pick']),purefirst=LABELS.index(u['pick']),
                    second=LABELS.index(t['backup']) if t.get('backup') in LABELS else -1,
                    low=float(low[0]),target=target(r),eligible=True,
                    strong_empty=empty,neutral=int(r['neutral']))
        for k in cols:cols[k].append(values[k])
    return predict_arrays(**{k:np.asarray(v) for k,v in cols.items()})


def encode(state):
    return '/'.join(map(str,state))


def decode(value):
    state=tuple(int(v) for v in value.split('/'))
    if len(state)!=4 or min(state)<0 or state[1]>(45*state[0])//100 or state[3]>(45*state[2]+55)//100:
        raise ValueError('分歧45累计额度记录异常')
    return state


def load_state(day,folder,cache):
    """Reconstruct from the most recent immutable accepted official report."""
    import httpx
    import previous_noon
    d=day-timedelta(days=1)
    while d>=START:
        try:
            rows=previous_noon.official(d,folder,cache)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code==404:
                d-=timedelta(days=1);continue
            raise
        if rows:
            vals={r.get('分歧45期后配额','') for r in rows}
            if len(vals)!=1:raise ValueError('历史配额批次不一致')
            value=vals.pop()
            if value:return decode(value)
            if any(r.get('分歧45状态')==ACTIVE for r in rows):
                raise ValueError('历史已应用预测缺少配额')
        d-=timedelta(days=1)
    return ZERO


def allocate(items,before):
    """items are the current (group, day, sid, score, reverse) candidates."""
    state=list(before);chosen=set()
    groups=defaultdict(list)
    for item in items:groups[item[0],item[1]].append(item)
    for (group,day),batch in sorted(groups.items()):
        i=GROUPS.index(group)*2
        state[i]+=len(batch)
        limit=(45*state[i]+(55 if i==2 else 0))//100
        available=limit-state[i+1]
        take=sorted(batch,key=lambda item:(-item[3],int(item[2])))[:available]
        chosen.update(item[2] for item in take)
        state[i+1]+=len(take)
    return chosen,tuple(state)


def apply(rows, generated, *, official_day=None, folder=None, cache=None, state_loader=load_state, predictor=None):
    """Called exactly after the unchanged ordinary tier allocator."""
    if not rows or (official_day is not None and official_day<START) or (official_day is None and generated.date()<MANUAL_START):
        return False
    for row in rows:row['divergence45']={}
    source='正式累计' if official_day is not None else '手动独立批'
    try:
        before=state_loader(official_day,folder,cache) if official_day is not None else ZERO
    except (OSError,ValueError,RuntimeError,KeyError) as exc:
        before=None
        print('分歧45历史配额待核，保留本批原建议：'+type(exc).__name__)
    except Exception as exc:
        import httpx
        if not isinstance(exc,httpx.HTTPError):raise
        before=None
        print('分歧45历史配额待核，保留本批原建议：'+type(exc).__name__)
    candidates=[]
    for row in rows:
        level,action,reason=row['tier']
        if not target(row):continue
        group=group_for(level,action)
        row['divergence45'].update(zip(COLUMNS[:5],[VERSION,('暂不推荐' if group is None else ACTIVE if before is not None else '配额待核'),action,reason,group or '']))
        if group is not None and before is not None:candidates.append(row)
    items=[];pred={}
    if candidates:
        roles,prob,marketprob,support=(predictor or predict_rows)(candidates)
        for j,row in enumerate(candidates):
            sid=row['sid'];group=row['divergence45']['分歧45组别'];q=prob[j]
            edge=float(q[2]-q[0]);reverse=edge>=.05 and int(support[j])>=2
            rank=q if group==GROUPS[0] else .75*q+.25*marketprob[j]
            gain=(1-2*rank[0] if reverse else rank[1])+.05*('＋' in row['tier'][1])
            items.append((group,(datetime.fromisoformat(row['at'])-timedelta(hours=12)).date(),sid,float(gain),reverse))
            displayed=np.empty(3);displayed[roles[j]]=q
            for k,v in zip(COLUMNS[5:8],displayed):row['divergence45'][k]=f'{v:.8f}'
            row['divergence45']['分歧45反向优势']=f'{edge:.8f}'
            row['divergence45']['分歧45反向支持数']=str(int(support[j]))
            pred[sid]=(roles[j],reverse)
    chosen,after=allocate(items,before) if before is not None else (set(),None)
    for row in candidates:
        sid=row['sid'];axes,reverse=pred[sid]
        level,_,_=row['tier']
        kind='reverse' if sid in chosen and reverse else 'keep' if sid in chosen else 'single'
        selected=(axes[1],axes[2]) if kind=='reverse' else (axes[0],axes[1]) if kind=='keep' else (axes[0],)
        row['tier']=(level,'＋'.join(LABELS[k] for k in selected),REASONS[kind])
    for row in rows:
        row['divergence45'].update({'分歧45期前配额':encode(before) if before is not None else '',
                                      '分歧45期后配额':encode(after) if after is not None else '',
                                      '分歧45额度来源':source})
    return True


def columns(row):
    d=row.get('divergence45',{})
    return [d.get(k,'') for k in COLUMNS]


def metadata(row):
    if row.get('分歧45版本')!=VERSION or row.get('分歧45状态')!=ACTIVE:return None
    if not target_csv(row):raise ValueError('分歧45非完全分歧')
    return dict(version=VERSION,group=row['分歧45组别'],old=row['分歧45原建议'],
                action=row['分级建议'],first=row['均衡版首选'],reverse=row['筛选说明']==REASONS['reverse'])


def verify_action(r):
    """Validate the new action, independent of the old-tier policy; caller verifies old policy."""
    d=metadata(r)
    if d is None:return False
    if group_for(r['推荐等级'],d['old'])!=d['group']:return False
    action=d['action'];first=d['first'];reason=r['筛选说明']
    values=[float(r[k]) for k in COLUMNS[5:8]]
    if not all(math.isfinite(v) and 0<=v<=1 for v in values) or abs(sum(values)-1)>1e-6:return False
    i=LABELS.index(first)
    market_units=[int(r[f'均衡版{k}概率'][:-1].replace('.','')) for k in LABELS]
    alt=max((k for k in range(3) if k!=i),key=lambda k:market_units[k])
    choices=action.split('＋')
    if reason==REASONS['single']:return choices==[first]
    if reason==REASONS['keep']:
        return len(choices)==2 and choices[0]==first and choices[1] in LABELS and choices[1]!=first and market_units[LABELS.index(choices[1])]+1>=market_units[alt]
    if reason!=REASONS['reverse'] or len(choices)!=2 or set(choices)!=set(LABELS)-{first}:return False
    # Rounded balanced probabilities can tie. Check the stored edge against either
    # admissible alternative when rounding obscures the original ordering.
    edge=float(r['分歧45反向优势']);support=int(r['分歧45反向支持数'])
    candidates=[k for k in range(3) if k!=i and market_units[k]+1>=market_units[alt]]
    return (edge>=.05-1e-7 and 2<=support<=3 and any(
        abs(edge-(values[3-i-k]-values[i]))<1e-6 for k in candidates))


def validate_batch(rows):
    if not rows or not any('分歧45版本' in r for r in rows):return
    before={r.get('分歧45期前配额','') for r in rows};after={r.get('分歧45期后配额','') for r in rows}
    source={r.get('分歧45额度来源','') for r in rows}
    if len(before)!=1 or len(after)!=1 or len(source)!=1:raise ValueError('分歧45配额字段不一致')
    b=before.pop();a=after.pop()
    if not b or not a:
        if b or a or any(metadata(r) for r in rows):raise ValueError('分歧45缺少配额')
        return
    state=list(decode(b))
    for r in rows:
        d=metadata(r)
        if d:
            i=GROUPS.index(d['group'])*2
            state[i]+=1;state[i+1]+=int('＋' in d['action'])
    if tuple(state)!=decode(a):raise ValueError('分歧45累计配额增量错误')

def report_stats(records):
    applied=[r for r in records if r.get('分歧45状态')==ACTIVE]
    targets=[r for r in records if r.get('分歧45版本')==VERSION]
    if not records or not any('分歧45额度来源' in r for r in records):return None
    return dict(version=VERSION,targets=len(targets),applied=len(applied),
                double=sum('＋' in r.get('分级建议','') for r in applied),
                reverse=sum(r.get('筛选说明')==REASONS['reverse'] for r in applied),
                pending=sum(r.get('分歧45状态')=='配额待核' for r in targets),
                quota_after=records[0].get('分歧45期后配额',''))


def report_line(stats):
    return (f"{VERSION} 完全分歧 {stats['targets']} 场，实际启用 {stats['applied']} 场，"
            f"双选 {stats['double']} 场，其中Top30直接反向 {stats['reverse']} 场，"
            f"配额待核 {stats['pending']} 场。")
