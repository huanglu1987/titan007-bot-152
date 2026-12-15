"""滚动拟合；只在2026年10月前的场次选择方案。主方案锁定后不变。"""
from sample import *
from inputs5 import load,ground_dev
from model5 import *
from history4 import prior
from threadpoolctl import threadpool_limits
from datetime import datetime
from titan import ZONE
from judge import to_csv
from pathlib import Path
def metrics(y,fav,first,p):
    ok=y==first
    draw=first==1
    valid=fav>=0
    return dict(n=len(y),hit=int(ok.sum()),acc=float(ok.mean()),picked=int(draw.sum()),drawhit=int((ok&draw).sum()),
        prec=float((ok&draw).sum()/max(1,draw.sum())),recall=float((ok&draw).sum()/(y==1).sum()),
        agree=float((first[valid]==fav[valid]).mean()),logloss=float(-np.log(p[np.arange(len(y)),y]).mean()))
def dev(d,y):
    chunks=[]
    for left,right in [('2025-08-01','2026-01-01'),('2026-01-01','2026-05-01'),('2026-05-01','2026-10-01')]:
        tr=d['at']<prior(left)
        va=(d['at']>=left)&(d['at']<right)
        assert tr.sum() and va.sum() and max(d['at'][tr])<prior(left)
        pred=probabilities(cut(d,va),train(cut(d,tr),y[tr]))
        chunks.append((va,pred,dict(start=left,end=right,n=int(tr.sum()),last=str(max(d['at'][tr])),val=int(va.sum()))))
    sel=np.any([a[0] for a in chunks],0)
    assert np.all(d['base'][sel]>=0)
    base=metrics(y[sel],d['fav'][sel],d['base'][sel],d['baseprob'][sel])
    records=[]
    for name in chunks[0][1]:
        p=np.vstack([z[1][name] for z in chunks])
        for floor in [.285,.295,.305,.315,.325]:
            for gap in [.055,.075,.095,.115]:
                first=decide(p,floor,gap)
                result=metrics(y[sel],d['fav'][sel],first,p)
                v=[]
                for mask,group,log in chunks:
                    sub=decide(group[name],floor,gap)
                    v.append(int((sub==y[mask]).sum()-(d['base'][mask]==y[mask]).sum()))
                records.append(dict(scheme=name,floor=floor,gap=gap,**result,periods=v))
    return base,records,[g[2] for g in chunks]
def show():
    d=load('开发')
    y=d.pop('target')
    base,records,periods=dev(d,y)
    print('基准',base)
    for name in dict.fromkeys(r['scheme'] for r in records):
        print(name)
        for r in records:
            if r['scheme']==name:
                print(r['floor'],r['gap'],r['hit']-base['hit'],r['picked'],r['drawhit'],round(r['prec']*100,2),round(r['agree']*100,2),round(r['logloss'],5),r['periods'])
if __name__=='__main__':
    with threadpool_limits(limits=1):show()
