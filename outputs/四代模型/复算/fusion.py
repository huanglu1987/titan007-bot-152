"""开发期前推选择。测试集不参与模型构建、调参或门槛选择。"""
from time import time
import sys,hashlib,json,itertools,csv
from pathlib import Path
import numpy as np
from scipy.special import logit,expit
from threadpoolctl import threadpool_limits
from evidence import features,load,split
from markets import indexes,M,dump,RULE
from history4 import prior
from collect import W,D,ROOT,digest,read,BOT,HISTORY,MARKET
from model import apply_fit,LABELS
from draw_model import fit_draw,predict_draw,combine
from train import fit
from football import norm

CONFIGS={'初盘':(False,True),'正午':(True,True),'去技术':(True,False)}
def logodds(x):
    return logit(np.clip(x,.00001,.99999))
def targets(rows):
    with np.load(D/'开发标签.npz') as t:
        j=indexes(t['sid'],np.array([r['sid'] for r in rows]))
        g=t['goals'][j]
        assert (g>=0).all() and max(t['at'][j])<prior('2026-10-01')
    return np.sign(g[:,1]-g[:,0])+1
def side_info(d,p):
    i=np.arange(len(p)); f=d['fav'].clip(0)
    side=np.where(p[:,0]>=p[:,2],0,2)
    return np.log(p[:,1]/p[i,side]),logodds(1-p[i,f]),side
def fit_models(d,y,key):
    p,x,fx,dx=features(d,*CONFIGS[key])
    use=d['fav']>=0
    dlog,flog,side=side_info(d,p)
    duel=(y==1)|(y==side)
    return dict(
        weights=fit(x,y,len(y)*.56,np.log(p)),
        upset=fit_draw(fx[use],flog[use],(y[use]!=d['fav'][use]).astype(float)),
        draw=fit_draw(dx,logodds(p[:,1]),(y==1).astype(float)),
        duel=fit_draw(dx[duel],dlog[duel],(y[duel]==1).astype(float)))
def predict(spec,d,key):
    prior,x,fx,dx=features(d,*CONFIGS[key])
    dlog,flog,side=side_info(d,prior)
    p=apply_fit(spec['weights'],x,np.log(prior))
    pdraw=predict_draw(spec['draw'],dx,logodds(prior[:,1]))
    duel=predict_draw(spec['duel'],dx,dlog)
    failure=predict_draw(spec['upset'],fx,flog)
    # 只调整唯一低赔项的份额，另外两项保持相对比例。
    i=np.arange(len(p)); fav=d['fav'].clip(0)
    newfav=np.where(d['fav']>=0,1-failure,p[i,fav])
    adjusted=p*((1-newfav)/(1-p[i,fav]))[:,None]
    adjusted[i,fav]=newfav
    joint=.62*p+.38*adjusted
    calib=combine(joint,.64*joint[:,1]+.36*pdraw)
    # 结合条件模型判断平局相对较强主客项，最后归一化为三分类。
    odds=duel/(1-duel)
    adjusted=calib.copy()
    adjusted[:,1]=.65*calib[:,1]+.35*odds*calib[i,side]
    pp=norm(adjusted)
    assert np.isfinite(pp).all() and np.all(pp>0) and np.allclose(pp.sum(1),1)
    return {'p':pp,'failure':np.where(d['fav']>=0,failure,-1.),'duel':duel,'prior':prior}
def strategy(d,out,margin):
    p=out['p']
    first=p.argmax(1)
    # 总进球、竞技实力和专门的条件比较都支持，才允许在最高项外优先选平。
    close=p.max(1)-p[:,1]
    signal=(out['duel']>=.39)&(p[:,1]>=.265)&((d['form'][:,1]>=.235)|(d['line'][:,2]<2.6))
    first=np.where(signal&(close<=margin),1,first)
    return first
def backup(d,out,first):
    # 仅在参照模型同场已有双选资格时选择第二项。
    other=out['p'].copy()
    other[np.arange(len(first)),first]=-1
    return np.where(d['second']>=0,other.argmax(1),-1)
def score_dev(d,y,first,p):
    ok=first==y
    valid=(d['fav']>=0)&(d['c'][:,2]>0)
    return dict(n=len(y),correct=int(ok.sum()),picked=int((first==1).sum()),hit_draw=int(((first==1)&ok).sum()),
                league_low=int((valid&(first==d['fav'])).sum()),denominator=int(valid.sum()),
                logloss=float(-np.log(p[np.arange(len(y)),y]).mean()))
def combine_batches(batches):
    return {k:np.concatenate([z[k] for z in batches]) for k in batches[0]}
def rolling(rows,d,y):
    dt=np.array([r['at'] for r in rows])
    assert (dt[1:]>=dt[:-1]).all()
    masks=[];log=[]
    for t,end in [('2026-01-01','2026-05-01'),('2026-05-01','2026-10-01')]:
        tr=dt<prior(t)
        val=(dt>=t)&(dt<end)
        masks.append((tr,val))
        log.append(dict(start=t,n=int(tr.sum()),end=str(dt[tr][-1]),pred=int(val.sum())))
    ids=np.any([v for t,v in masks],axis=0)
    pred={}
    for key in CONFIGS:
        def one(tr,val):
            return predict(fit_models(split(d,tr),y[tr],key),split(d,val),key)
        pred[key]=combine_batches([one(t,v) for t,v in masks])
    return split(d,ids),y[ids],pred,log
def select(dd,yy,pred):
    base=score_dev(dd,yy,dd['first'],dd['base'])
    grid=[]
    for key,out in pred.items():
        for margin in [0,.02,.04,.055,.07,.085,.10,.115,.13,.145,.16,.18]:
            first=strategy(dd,out,margin)
            stats=score_dev(dd,yy,first,out['p'])
            grid.append(dict(key=key,margin=margin,**stats))
    primary=[r for r in grid if r['key']!='去技术' and r['picked']>base['picked']
             and r['league_low']<=base['league_low'] and r['logloss']<base['logloss']+.006]
    if not primary:primary=[r for r in grid if r['key']!='去技术' and r['picked']>base['picked']]
    if not primary:raise ValueError('无有效候选')
    # 主检验兼顾首选准确率和平局，误差在两场以内优先多命中平局。
    peak=max(r['correct'] for r in primary)
    main=max((r for r in primary if r['correct']>=peak-2),key=lambda r:(r['hit_draw'],-r['logloss'],-r['margin']))
    aligned=[r for r in grid if r['key']==main['key']]
    balanced=max(aligned,key=lambda r:(-abs(r['picked']/len(yy)-.15),r['correct']))
    return {'baseline':base,'main':main,'balanced':balanced,'grid':grid}
def lock(path):
    rows,d=load('开发',path)
    y=targets(rows)
    dd,yy,pred,log=rolling(rows,d,y)
    results=select(dd,yy,pred)
    out={'stages':log,'rules':results,'reference':RULE,
         'models':{key:fit_models(d,y,key) for key in CONFIGS}}
    if path is None:
        print('开发无射门数据检查',results['baseline'],results['main'],results['balanced'])
        dump(W/'dry.json',out)
        return
    dump(M/'融合规则.json',out)
    items=[*M.glob('*.*'),D/'开发参照.gz',path,D/'独立清单.gz',D/'全域清单.gz',D/'补充战绩.gz',
           D/'过往半场与赛历.gz',D/'分期赛前信号.npz',D/'开发标签.npz',HISTORY,MARKET,*[Path(__file__).parent/name for name in
           ('profiles.py','history4.py','markets.py','evidence.py','football.py','fusion.py','snapshots.py','judge.py','pure.py')]]
    hashes={str(p.resolve().relative_to(ROOT.parent)):digest(p) for p in items}
    protocol={'files':hashes,'locked':time(),'train':len(y),'train_last':max(r['at'] for r in rows),
          'test':'2026-10-01 12:00 至 2026-12-11 12:00 前，按北京时间正午批次',
          'primary':'独立清单中所有比赛，胜平负首选配对差，双选场次固定，按正午批次重采样',
          'secondary':'全域随机用于覆盖性复核，平局强化作为次要对照，参数不因检验结果修改',
          'deployment':'以总体准确率为主。主检验首选差异可信且全域同向、平局首选命中增加、与低赔一致率下降，才考虑替换3.1。'}
    dump(ROOT/'检验前锁定.json',protocol)
    print('已冻结',results['baseline'],results['main'],results['balanced'],flush=True)
def verify():
    fixed=json.loads((ROOT/'检验前锁定.json').read_text())
    for name,h in fixed['files'].items():
        if digest(ROOT.parent/name)!=h:raise ValueError('文件变化 '+name)
    return json.loads((M/'融合规则.json').read_text())
if __name__=='__main__':
    with threadpool_limits(limits=1):lock(None if '--dry' in sys.argv else D/'技术训练.gz')
