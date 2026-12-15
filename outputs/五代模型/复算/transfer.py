"""从以往赛历学习让球与进球环境下的平局和胜负残差。本场仅代入初盘字段。"""
from sample import *
from history4 import prior, FOLDS
from markets import indexes
from model import hour
from collections import defaultdict
import math
import numpy as np
import xgboost as xgb
from scipy.special import expit,logit
import time
W=co.W

def prior_scores(line,total):
    g=total.clip(1.5,6.)
    h=line.clip(-5.,5.)
    draw=(.255*(2.75/g)**.62*np.exp(-.57*h*h/g)).clip(.009,.5)
    side=1.36*h*np.sqrt(2.75/g)
    return np.c_[logit(draw),side]

def state():
    return [0.,0.,0.,0.,0.,0.,0.,0.]
def advance(s,t,lg,vals):
    k=math.exp(-max(0,t-s[0])/(24*(410 if lg else 150)))*(.997 if lg else .974)
    s[0]=t
    for i,x in enumerate(vals,1):s[i]=k*s[i]+x
def summarize(s,t,lg=False):
    if not s[0]:return (0.,)*7
    age=math.exp(-max(0,t-s[0])/(24*(410 if lg else 150)))
    scale=age/((45. if lg else 9.)+s[1]*age)
    return tuple(x*scale for x in s[1:])
def update(rec,lgs,clubs):
    t,lg,h,a,g,b,v,z=rec
    diff=min(4,max(-4,g-b))
    total=min(8,g+b)
    equal=float(g==b)
    p=.255*(2.75/max(1.5,z))**.62*math.exp(-.57*v*v/max(1.5,z))
    dr=equal-p
    pace=total-z
    resid=diff-v
    advance(lgs[lg],t,True,(1.,dr,pace,resid,abs(resid)-1.25,equal-.25,z-2.75))
    for who,role in ((h,1),(a,-1)):
        advance(clubs[lg,who],t,False,(1.,dr,pace,role*resid,abs(resid)-1.25,role*v,z-2.75))
def rolling(history,targets,past):
    # 日历盘口只在该场结束后登记。预测前一律预留至少32小时。
    def gen():
        for r in history:
            vals=past.get(r['sid'])
            if vals is None:continue
            v,z=vals[-2:]
            if v is None or z is None or not (1.25<=z<=7 and abs(v)<=6):continue
            yield hour(r['at']),r['lg'],r['home'],r['away'],r['hg'],r['ag'],v,z
    lgstat,club=defaultdict(state),defaultdict(state)
    stream=gen();rec=next(stream,None)
    last=0
    out=[]
    for r in targets:
        t=hour(r['at'])
        assert t>=last
        last=t
        while rec and rec[0]<=t-32:
            update(rec,lgstat,club)
            rec=next(stream,None)
        lg=r['lg']
        l=summarize(lgstat[lg],t,True)
        h=summarize(club[lg,r['home']],t)
        a=summarize(club[lg,r['away']],t)
        out.append([*l,min(h[0],a[0]),h[1]+a[1],abs(h[1]-a[1]),h[2]+a[2],h[3]-a[3],
                    h[4]+a[4],h[5]-a[5],abs(h[5]-a[5]),h[6]+a[6]])
    return np.asarray(out,'f4')

def predictors(h,c,p,resid,line,total):
    # 让球与总盘只进偏置以及连续差值，避免把离散盘口端点直接用作分箱。
    x=np.column_stack([h[:,[0,4,5,7,9,10,11,12,13,18,20,23]],c[:,[0,2,4,6,7,9,10,13,14,18,19,20,21,25,27,30]],
        p[:,[0,3,4,8,13,14,15,16,17,18,21,22,23,26,27,28,29,30,32,33,34,35,37,38,39]],resid,
        h[:,11]-total,p[:,38]-total,h[:,18]-line,c[:,0]-line,p[:,35]-line,resid[:,13]-line,
        abs(h[:,18])-abs(line),abs(p[:,35])-abs(line)])
    return np.ascontiguousarray(x,dtype='f4')

def input_basic(rows):
    with np.load(W/'index.npz') as z:
        j=indexes(z['sid'],np.asarray([r['sid'] for r in rows]))
    return [np.load(W/(s+'.npy'),mmap_mode='r')[j] for s in ('basic','context','profiles')]

def archive():
    history=list(read(HISTORY))
    past={r[0]:r[-2:] for r in read(D/'过往半场与赛历.gz')}
    # 只为较早样本读取训练用的赛历盘。检验期本场赛历盘口不会进入训练表。
    train=[]
    for r in history:
        if r['at']>=prior(FOLDS[-1]):break
        line,total=past.get(r['sid'],(None,None))
        if line is None or total is None or not (1.25<=total<=7 and abs(line)<=6):continue
        train.append(r)
    ids=np.asarray([r['sid'] for r in train])
    line,total=np.array([past[k] for k in ids],float).T
    refs={r['sid'] for file in (MARKET,D/'开发参照.gz',D/'全域参照.gz',DATA/'追加抽样.gz') for r in read(file)}
    needed=set(ids)|refs
    take=[r for r in history if r['sid'] in needed]
    res=rolling(history,take,past)
    sid=np.array([r['sid'] for r in take])
    r=res[indexes(sid,ids)]
    small=np.isin(sid,list(refs))
    np.savez_compressed(DATA/'过往偏差.npz',sid=sid[small],r=res[small])
    x=predictors(*input_basic(train),r,line,total)
    score=prior_scores(line,total)
    y=np.array([1+np.sign(r['ag']-r['hg']) for r in train])
    at=np.array([r['at'] for r in train])
    del history,past,take
    log=[]
    for begin in FOLDS:
        rec={'start':begin}
        use=at<prior(begin)
        rec['last']=str(at[use][-1]);rec['n']=int(use.sum())
        for target,k in (('平局',0),('胜负',1)):
            mask=use if not k else use&(y!=1)
            binary=(y==1) if not k else (y==0)
            m=xgb.QuantileDMatrix(x[mask],label=binary[mask].astype('f4'),base_margin=score[mask,k],max_bin=64,nthread=3)
            params=dict(objective='binary:logistic',tree_method='hist',nthread=3,base_score=.5,eta=.075,max_depth=3,
                        subsample=.92,colsample_bytree=.84,reg_lambda=85,max_bin=64,min_child_weight=170,seed=1226)
            model=xgb.train(params,m,55)
            model.save_model(WEIGHT/(begin+target+'.ubj'))
            rec[target]=int(mask.sum())
        log.append(rec)
        print(rec,flush=True)
    save(WEIGHT/'历史学习.json',log)

def extra(rows):
    with np.load(DATA/'过往偏差.npz') as z:
        return z['r'][indexes(z['sid'],np.asarray([r['sid'] for r in rows]))]
def apply(rows,h,c,p,r,line,total):
    x=predictors(h,c,p,r,line,total)
    days=np.array([a['at'] for a in rows])
    out=np.zeros((len(x),2))
    assert min(days)>=FOLDS[0]
    for start,end in zip(FOLDS,FOLDS[1:]+['9999']):
        mask=(days>=start)&(days<end)
        if not mask.any():continue
        for k,target in enumerate(('平局','胜负')):
            b=xgb.Booster()
            b.load_model(WEIGHT/(start+target+'.ubj'));b.set_param({'nthread':2})
            out[mask,k]=b.inplace_predict(x[mask],predict_type='margin',base_margin=np.zeros(mask.sum()))
    return out.clip(-.45,.45)
if __name__=='__main__':archive()
