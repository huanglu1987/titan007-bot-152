"""额外对照预先指定。每周只根据过往可结算的参照样本校准两条分支，追加样本的标签不参与。"""
from choices import *
from datetime import date,timedelta
import csv
PAST=V4/'全域至少5家逐场.csv'
def bank():
    from model import LABELS
    d=load('原组')
    arows=list(csv.DictReader(PAST.open(encoding='utf-8-sig')))
    np.testing.assert_array_equal([int(a['比赛号']) for a in arows],d['sid'])
    np.testing.assert_array_equal([a['开球时间'] for a in arows],d['at'])
    return d,arows
def refresh(d,ref,raw,b):
    from model import LABELS
    p=probabilities(d,b)['稳健融合']
    x=axes(p)
    ph=probabilities(ref,b)['稳健融合']
    old=axes(ph)
    def vars(t,o):
        return [np.column_stack([o[:,0],abs(o[:,1]),t['change'][:,0],t['dev'][:,0],t['skill'][:,0]-o[:,0],
            t['redraw'],t['ageleague'],t['women'],t['friendly'],t['count'],t['n'],t['moves'],t['total']]),
            np.column_stack([o[:,1],t['change'][:,1],t['dev'][:,1],t['skill'][:,1]-o[:,1],
            t['count']*o[:,1],t['moves']*o[:,1],t['n']*o[:,1],t['strong'][:,1]-t['common'][:,1],
            (t['ah'][:,1]-o[:,1])*t['has'],t['past'][:,1]-o[:,1]])]
    hist=vars(ref,old)
    new=vars(d,x)
    mono=date(2026,10,1)
    logs=[]
    while mono<date(2026,12,11):
        t=mono.isoformat()+' 12:00'
        mono+=timedelta(days=7)
        mask=(d['at']>=t)&(d['at']<mono.isoformat()+' 12:00')
        last=prior(t)
        a=(ref['at']<last)&(ref['observed']>0)
        if not mask.any() or a.sum()<700:continue
        assert max(ref['at'][a])<last<=min(d['at'][mask])
        assert not set(ref['sid'][a]) & set(d['sid'][mask])
        y=np.array([LABELS.index(raw[i]['赛果']) for i in np.flatnonzero(a)])
        for j in (0,1):
            i=(y!=1) if j else np.ones(len(y),bool)
            target=(y==0 if j else y==1).astype(float)
            fit=logistic(hist[j][a][i],target[i],old[a,j][i],.50)
            delta=correction(new[j][mask],fit)
            x[mask,j]+=np.clip(.65*delta,-.15,.15)
        logs.append(dict(start=t,cut=last,n=len(y),last=str(max(ref['at'][a])),size=int(mask.sum())))
    pp=recouple(x)
    has=d['observed']>0
    return (np.where(has[:,None],pp,d['baseprob']),np.where(has,decide(pp,.305,.115),d['base'])),logs
