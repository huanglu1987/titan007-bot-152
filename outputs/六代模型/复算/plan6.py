"""固定时间段。在读入检验赛果之前，训练、冻结首选及全部删块对照。"""
from underdog6 import *
from scipy.stats import rankdata
from itertools import product
from model5 import odds_features
def now6():return datetime.now(ZONE).isoformat(timespec='seconds')
NAMES6={'odds':'初赔最低项','base':'3.1 重建','five':'五代补充','six':'六代主方案','top':'六代最高概率','wide':'六代扩大判冷',
    'core':'去掉四类新资料','sans_tech':'去掉进攻质量','sans_team':'去掉阵容与伤停','sans_injury':'去掉伤停','sans_cash':'去掉成交方向','no_asia':'无本场亚盘的独立对照'}
EXCLUDE={'six':[], 'core':['att','xi','fpl','cash'],'sans_tech':['att'],'sans_team':['xi','fpl'],'sans_injury':['inj','fpl'],'sans_cash':['cash'],'no_asia':['no_asia']}
def mute(d,fields):
    e=d.copy()
    for k in fields:
        if k=='no_asia':
            # 历史亚盘和大小球的首次发布时间不全。重建一条不使用本场亚盘、大小球、3.1 和五代输出的对照。
            for field in ['has','count','hand','dev','asd']:
                e[field]=np.zeros_like(d[field])
            e['total']=np.full_like(d['total'],2.65)
            e['ah']=d['open']
            e['robust']=e['prob']=recouple(odds_features(e)[0])
            e['five']=supported(e,e['prob'])
        elif k=='inj':
            e['xi']=d['xi'].copy();e['xi'][:,:,8:12]=0.
        else:e[k]=np.zeros_like(d[k])
    return e
def auc6(z,actual):
    n=int(actual.sum());m=len(z)-n
    return None if not n*m else float((rankdata(z)[actual].sum()-n*(n+1)*.5)/(n*m))
def validation(d,y):
    tr=d['at']<prior(VAL)
    a=d['at']>=VAL
    assert not (a&tr).any()
    m=train6(cut6(d,tr),y[tr])
    q=cut6(d,a);y=y[a];base=q['five']
    i,f,u,v=view(q)
    r=raw(q,m)
    def measure(p,pick):
        hit=(pick==y)
        upset=(pick==u)&v
        dr=pick==1
        return dict(hit=int(hit.sum()),n=len(y),pickD=int(dr.sum()),hitD=int(hit[dr].sum()),
           pickU=int(upset.sum()),hitU=int(hit[upset].sum()),agree=int((pick==q['fav']).sum()),
           precD=float(hit[dr].mean()) if dr.any() else 0.,precU=float(hit[upset].mean()) if upset.any() else 0.,
           logloss=float(-np.mean(np.log(p[i,y]))),brierL=float(np.mean((p[i,u][v]-(u[v]==y[v]))**2)),
           aucL=auc6(p[i,u][v],u[v]==y[v]))
    ref=measure(q['prob'],base)
    trials=[]
    for x,w in product((.25,.55,1.),(.35,.75,1.1)):
        p=probs(q,r,x,w)
        for margin,draw in product((.0,.035,.07),('保持','适中','放开','收窄')):
            pick=anchored(q,r,p,margin,draw)
            val=measure(p,pick)
            # 在可解释的限幅内，优先总体净命中，兼顾两类首选的真实命中及概率损失。
            delta=val['hit']-ref['hit']
            score=(delta+.32*(val['hitU']-ref['hitU'])+.18*(val['hitD']-ref['hitD'])
                +145*min(0.,val['precU']-ref['precU'])+150*(val['precD']-ref['precD'])
                -1100*(val['logloss']-ref['logloss'])-1350*(val['brierL']-ref['brierL']))
            valid=(val['agree']<=ref['agree'] and val['pickU']>=ref['pickU'] and
                   val['hitD']>=.95*ref['hitD'] and val['pickD']>=.93*ref['pickD'])
            trials.append(dict(scale=x,weight=w,margin=margin,draw=draw,score=score,eligible=valid,**val))
    best=max((z for z in trials if z['eligible']),key=lambda z:z['score'])
    return dict(nfit=int(tr.sum()),nvalid=int(a.sum()),base=ref,best=best,grid=trials)
def apply6(d,model,config):
    r=raw(d,model);p=probs(d,r,config['scale'],config['weight'])
    pick=anchored(d,r,p,config['margin'],config['draw'])
    return p,pick,r
def paths6():
    return [L/x for x in ('统一赛前.gz','基础概率.npz','附加信号.npz','训练赛果.npz','午前英超出勤.gz',
              '先前首发伤停.gz','补充技术.gz','午前市场成交.gz','市场赛程对照.gz')]+[
        S/'复算'/(f+'.py') for f in ('gather6','availability6','base6','cash6','public6','signals6','underdog6','plan6')]
def freeze():
    assert not (S/'模型锁定.json').exists()
    all_d=load6()
    train=all_inputs(all_d)
    y=outcome6(train)
    val=validation(train,y)
    cfg=val['best']
    print('10月',val['base'],cfg,flush=True)
    save(M6/'十月选择.json',val)
    for k,cols in EXCLUDE.items():
        model=train6(mute(train,cols),y)
        save(M6/(k+'.json'),model)
    plan=dict(scorer=digest(S/'复算/evaluate6.py'),time=now6(),validation=VAL,cutoff=LIMIT,test=TEST,fresh=OUT,training=len(y),last=str(max(train['at'])),
       primary='11月1日中午起原组、追加和末两日新期。另列含额外存档的全部检验、前40天随机组及末两日新期。',
       warnings='同一批次唯一最低项是主或客的比赛，按对面获胜概率排序，取每天前15%，四舍五入，按比赛号打破同分。另列低于1.8场次和等初赔档等名额结果。预警不计首选命中。',
       confirm='比较五代补充、3.1与初赔。区间按午报日配对自助法，重复20000次。只有新期未用于此前五代研究。',
       selection=cfg,models=EXCLUDE,names=NAMES6,
       files={str(p.relative_to(S)):digest(p) for p in paths6()+list(sorted(M6.glob('*.json')))})
    save(S/'模型锁定.json',plan)
    print('训练完毕',plan['time'],flush=True)
def get_lock():
    lock=json.loads((S/'模型锁定.json').read_text())
    assert all(digest(S/k)==v for k,v in lock['files'].items())
    return lock
def testset():
    d=load6();d=cut6(d,d['at']>=TEST)
    assert np.all(d['n']>=5) and np.all(np.char.add(d['days'],' 12:00')<=d['at'])
    return d
def predictions(d,lock):
    opts={'odds':(recouple(d['common']),d['prices'].argmin(1)),'base':(d['baseprob'],d['base']),'five':(d['prob'],d['five'])}
    for k,cols in EXCLUDE.items():
        m=json.loads((M6/(k+'.json')).read_text())
        p,first,r=apply6(mute(d,cols),m,lock['selection'])
        opts[k]=p,first
        if k=='six':
            opts['top']=(p,choose6(d,r,p,'最高'))
            opts['wide']=(p,choose6(d,r,p,'拓展'))
    assert set(opts)==set(NAMES6)
    return opts
def emit():
    assert not (S/'预测锁定.json').exists()
    d=testset()
    lock=get_lock()
    opts=predictions(d,lock)
    z={'sid':d['sid']}
    for k,(p,first) in opts.items():
        assert p.shape==(len(d['sid']),3) and np.all(np.isfinite(p)) and (p>0).all() and np.allclose(p.sum(1),1.)
        assert np.isin(first,[0,1,2]).all()
        z[k]=p;z[k+'_pick']=first
    path=L/'检验预测.npz'
    np.savez_compressed(path,**z)
    save(S/'预测锁定.json',dict(time=now6(),n=len(d['sid']),signature=digest(path),model=digest(S/'模型锁定.json')))
    print('预测锁定',len(d['sid']),Counter(d['group']))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for task in sys.argv[1:]:
            if task=='dry':
                train=all_inputs(load6(True))
                v=validation(train,outcome6(train))
                for t in [v['base'],v['best']]:print(t)
            elif task=='freeze':freeze()
            elif task=='predict':emit()
            else:raise ValueError(task)
