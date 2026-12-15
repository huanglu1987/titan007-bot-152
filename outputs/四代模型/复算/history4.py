"""战绩特征全部使用开球前至少 32 小时已经开赛的比赛。当前行永不读取比分。"""
from collect import D,W,BOT,HISTORY,read,digest
from datetime import datetime,timedelta
import sys,math,json
from collections import defaultdict,deque
from itertools import chain
import numpy as np
import model,context_form
from model import hour,label
from train import fit_tree
def prior(t):
    return (datetime.fromisoformat(t)-timedelta(hours=32)).strftime('%Y-%m-%d %H:%M')
FOLDS=['2024-08-01','2025-03-01','2025-08-01','2026-01-01','2026-05-01','2026-10-01']
def input_rows():
    return chain(read(D/'补充战绩.gz'),read(HISTORY))
def features():
    model.LAG_H=context_form.LAG_H=32
    hist=list(input_rows())
    n0=n=len(hist)
    n0-=654983
    sid=np.array([r['sid'] for r in hist],dtype='i8')
    at=np.array([r['at'] for r in hist],dtype='U16')
    assert n==len(set(sid)) and (at[1:]>=at[:-1]).all() and n0>0
    # 下面两列只用于生成训练标签。阶段外的标签放在独立评分程序，禁止用于选模。
    tg=np.array([[r['hg'],r['ag']] if r['at']<prior(FOLDS[-1]) else [-1,-1] for r in hist],dtype='i2')
    np.savez(W/'index.npz',sid=sid,at=at,goals=tg,n0=n0)
    print('战绩与开发标签',n,n0,flush=True)
    h=model.history_features(hist,hist)
    np.save(W/'basic.npy',h.astype('f4'))
    assert np.isfinite(h).all()
    del h
    print('完成基础战绩',flush=True)
    c=context_form.context_features(hist,hist)
    assert np.isfinite(c).all()
    np.save(W/'context.npy',c.astype('f4'))
    print('完成联赛与近期战绩',flush=True)
def refit_base():
    cache=W.parent/'bands'
    a=W/'base31.npz'
    if (cache/'features32.npz').exists() and (cache/'form32.npz').exists():
        with np.load(cache/'features32.npz') as z,np.load(cache/'form32.npz') as p:
            assert str(z['key'])==digest(HISTORY)+digest(BOT/'model.py')+digest(BOT/'context_form.py')
            np.savez(a,h=z['base'],c=z['ctx'],ids=p['ids'],form=p['probs'])
    else:
        model.LAG_H=context_form.LAG_H=32
        hist=list(read(HISTORY))
        h=model.history_features(hist,hist)
        c=context_form.context_features(hist,hist)
        dates=np.array([r['at'] for r in hist])
        y=np.array([label(r) if r['at']<prior(FOLDS[-1]) else -1 for r in hist])
        ids=np.array([r['sid'] for r in hist])
        del hist
        out=np.zeros((len(ids),3))
        xx=np.column_stack([h,c]).astype('f4')
        for start,end in zip(FOLDS,FOLDS[1:]+['9999']):
            i,j,k=dates.searchsorted([prior(start),start,end])
            for x in (xx[:,:h.shape[1]],xx):
                m=fit_tree(x[:i],y[:i],'form')
                out[j:k]+=.5*model.apply_fit(m,x[j:k])
        take=dates>=FOLDS[0]
        np.savez(a,h=h,c=c,ids=ids[take],form=out[take])
    print('就绪',a.name)
if __name__=='__main__':
    W.mkdir(exist_ok=True,parents=True)
    for arg in sys.argv[1:]:{'base':features,'ref':refit_base}[arg]()
