"""冻结无标签预测之后才接入赛果。配对重采样以北京时间正午批次为单位。"""
import csv,sys,json
from collections import Counter
from datetime import datetime,timedelta
import numpy as np
from scipy.stats import rankdata
from collect import ROOT,BOT,D,read,write,HISTORY,digest
from fusion import predict,strategy,backup,verify,CONFIGS
from markets import dump,summary
from evidence import load
from model import label,LABELS
from dataset import csv_safe
from threadpoolctl import threadpool_limits

GROUPS=['独立','全域']
NAMES={'base':'原版3.1','main':'四代主方案','balanced':'四代加强首平','top':'四代只取概率最高',
       '初盘':'四代只用初盘','正午':'四代加入午前变赔','去技术':'四代去掉技术统计与角球',
       'form':'四代纯竞技融合','oldform':'原版纯战绩最高项','strength':'跨赛事竞技实力','dc':'低比分校正','bi':'双变量泊松',
       'pastline':'仅战绩与历史盘口'}
def to_csv(path,header,rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(header)
        for row in rows:
            assert len(row)==len(header),(len(row),len(header))
            w.writerow([csv_safe(v) for v in row])
def candidates(d,spec):
    res={k:predict(spec['models'][k],d,k) for k in CONFIGS}
    main=spec['rules']['main']
    out=res[main['key']]
    f=strategy(d,out,main['margin'])
    scores={'base':(d['base'],d['first'],d['second']),'main':(out['p'],f,backup(d,out,f))}
    for k,v in [('balanced',out),('top',out)]+list(res.items()):
        m=0 if k=='top' else spec['rules']['balanced']['margin'] if k=='balanced' else main['margin']
        a=strategy(d,v,m)
        scores[k]=(v['p'],a,backup(d,v,a))
    for k in ['form','oldform','strength','dc','bi','pastline']:
        scores[k]=(d[k],d[k].argmax(1),np.full(len(f),-1))
    return scores,out
def save_predictions(group,spec):
    rows,d=load(group,D/'技术全期.gz')
    assert len(rows)==10000
    assert all('hg' not in r and 'ag' not in r and 'y' not in r for r in rows)
    scores,out=candidates(d,spec)
    packed=dict(ids=np.array([r['sid'] for r in rows]),failure=out['failure'],duel=out['duel'],
                prices=d['prices'],fav=d['fav'],c=d['c'],tech=d['tech'],corners=d['corners'],
                mu=d['mu'],low=d['low'],drawtypes=d['draws'],move=d['move'])
    for k,(p,f,s) in scores.items():
        assert (p>0).all() and np.allclose(p.sum(1),1) and not np.any(f==s)
        if k not in ['form','oldform','strength','dc','bi','pastline']:assert np.array_equal(s>=0,d['second']>=0)
        packed['p'+k]=p
        packed['f'+k]=f
        packed['s'+k]=s
    np.savez_compressed(D/(group+'预测.npz'),**packed)
    print('无标签预测',group,len(rows),flush=True)
def freeze():
    spec=verify()
    for g in GROUPS:save_predictions(g,spec)
    sources=[D/(g+part) for g in GROUPS for part in ('预测.npz','参照.gz')]+[D/'技术全期.gz']
    dump(ROOT/'预测锁定.json',{p.name:digest(p) for p in sources})

def bootstrap(days,diff,n=10000):
    _,ids=np.unique(days,return_inverse=True)
    cnt=np.bincount(ids)
    delta=np.bincount(ids,weights=diff.astype(float))
    draws=np.random.default_rng(4013).integers(len(cnt),size=(n,len(cnt)))
    z=delta[draws].sum(1)/cnt[draws].sum(1)
    return [round(float(a)*100,4) for a in np.quantile(z,[.025,.975])]
def pct(x,y):return None if not y else round(100*float(x)/float(y),6)
def count(v):return int(v.sum())
def auc(y,p):
    n=count(y)
    if n==0 or n==len(y):return None
    return float((rankdata(p)[y].sum()-n*(n+1)/2)/(n*(len(y)-n)))
def stats(y,p,f,s,fav,valid,ref,days=None):
    n=len(y)
    assert n
    ok=f==y;cover=ok|(s==y);picked=f==1;draw=y==1;hit=count(ok&draw)
    high=p[np.arange(n),f]>=.6
    unique=fav>=0
    correct=count(ok)
    against=valid&(f!=fav)
    info={'n':n,'hit':correct,'acc':pct(correct,n),'double':count(s>=0),'cover':count(cover),'coverage':pct(count(cover),n),
          'selected':count(picked),'drawpct':pct(count(picked),n),'draws':count(draw),'drawhit':hit,
          'recall':pct(hit,count(draw)),'precision':pct(hit,count(picked)),'drawcover':count(draw&cover),
          'valid':count(valid),'agree':count(valid&(fav==f)),'agreement':pct(count(valid&(fav==f)),count(valid)),
          'unique':count(unique),'all_agree':pct(count(unique&(fav==f)),count(unique)),
          'oppose':count(against),'oppose_hit':count(against&ok),'oppose_low_hit':count(against&(fav==y)),
          'gain':count(ok&~ref),'loss':count(~ok&ref),'net':correct-count(ref),
          'logloss':float(-np.log(p[np.arange(n),y]).mean()),'brier':float(np.square(p-np.eye(3)[y]).sum(1).mean()),
          'high':count(high),'highhit':count(high&ok),'highvalid':count(high&valid),'highlow':count(high&valid&(fav==f)),
          'confusion':(np.eye(3,dtype=int)[y].T@np.eye(3,dtype=int)[f]).tolist()}
    if days is not None:
        info['ci']=bootstrap(days,ok.astype(int)-ref)
        info['level_ci']=bootstrap(days,ok)
    return info
def pair_change(y,old,new):
    out={}
    for k,v in [('新增首平',(old!=1)&(new==1)),('撤回首平',(old==1)&(new!=1)),('主客互换',(old!=1)&(new!=1)&(old!=new))]:
        out[k]=[count(v),count(v&(old==y)),count(v&(new==y))]
    return out
def name(f):return LABELS[int(f)] if f>=0 else ''
def rows_csv(rows,m,y,g):
    for i,r in enumerate(rows):
        a,b=m['prices'][i]
        data=[r['sid'],r['at'],r['batch'],r['league'],r['home'],r['away'],r['quality'],int(m['c'][i,0]),int(m['c'][i,1]),
            name(m['fav'][i]),round(a,6) if a else '',round(b,6) if a else '',int(m['c'][i,4]),int(m['tech'][i,1]>0),
            int(m['tech'][i,9]>0),int(m['corners'][i,1]>0),*m['mu'][i].round(5),*m['low'][i].round(6),
            round(float(m['failure'][i]),6) if m['fav'][i]>=0 else '']
        for k in ('base','main','balanced','form'):
            data.extend([name(m['f'+k][i]),name(m['s'+k][i]),*m['p'+k][i].round(7)])
        sid=r['sid']
        yield data+[f'{g[i,0]}-{g[i,1]}',name(y[i])]+[int(m['f'+k][i]==y[i]) for k in ('base','main','balanced')]+[
            r.get('eu_issue',''),r.get('ah_issue',''),'https://bf.titan007.com/football/Over_'+r['page'].replace('-','')+'.htm',
            f'https://1x2.titan007.com/oddslist/{sid}.htm',f'https://m.titan007.com/Analy/Analysis/{sid}.htm']
HEADER=['比赛号','开球时间','午报批次','赛事','主队','客队','可用数据','欧赔家数','亚盘家数','最低项','最低初赔','次低减最低','午前同公司数','历史射门','历史xG','历史角球',
        '主队进球均值','客队进球均值','比分模型0比0概率','比分模型1比1概率','低赔失效概率']+[k+w for k in ('3.1','四代','加强平局','纯竞技') for w in ('首选','次选','胜概率','平概率','负概率')]+[
        '比分','赛果','3.1首选命中','四代首选命中','加强平局命中','欧赔读取问题','亚盘读取问题','完场页','欧赔页','分析页']
def assess(group,labels):
    rows=list(read(D/(group+'参照.gz')))
    m=dict(np.load(D/(group+'预测.npz')))
    assert np.array_equal(m['ids'],[r['sid'] for r in rows])
    looked=[labels[i] for i in m['ids']]
    assert all(all(r[k]==z[k] for k in ('at','home','away','lg')) for r,z in zip(rows,looked))
    y=np.array([label(r) for r in looked])
    g=np.array([[r['hg'],r['ag']] for r in looked])
    days=np.array([r['batch'] for r in rows])
    weeks=np.array([datetime.fromisoformat(x).toordinal()//7 for x in days])
    fav=m['fav']
    valid=(fav>=0)&(m['c'][:,2]>0)
    first=m['fbase']; ref=first==y
    def report(k,sel=slice(None),interval=False):
        return stats(y[sel],m['p'+k][sel],m['f'+k][sel],m['s'+k][sel],fav[sel],valid[sel],ref[sel],days[sel] if interval else None)
    vals={k:report(k,interval=k in ('base','main','balanced')) for k in NAMES}
    tab=summary(rows)
    tab.update(tech=count(m['tech'][:,1]>0),xg=count(m['tech'][:,9]>0),prevCorner=count(m['corners'][:,1]>0),
               leagues=len(set(r['lg'] for r in rows)),start=str(min(days)),end=str(max(days)),days=len(set(days)),prior=sum(bool(r.get('prior')) for r in rows))
    sel={'双盘齐且最低唯一':valid,'其他比赛':~valid,'无欧亚盘':(m['c'][:,:2].sum(1)==0),'有技术统计':m['tech'][:,1]>0,
         '有历史xG':m['tech'][:,9]>0,'可核午前变赔':m['c'][:,4]>=3,'近似均赔':valid&(m['prices'][:,1]<.15)}
    for q in sorted(set(r['quality'] for r in rows)):sel['数据·'+q]=np.array([r['quality']==q for r in rows])
    for month in sorted(set(x[:7] for x in days)):sel[month]=np.array([x[:7]==month for x in days])
    cuts={k:{j:report(j,ok) for j in ('base','main','balanced','初盘','正午','去技术')} for k,ok in sel.items() if ok.any()}
    bands=[]
    for i,(lo,hi) in enumerate(zip([0,1.5,1.8,2.1,2.4],[1.5,1.8,2.1,2.4,9999])):
        for j,(a,b) in enumerate(zip([0,.15,.4,.8,1.5],[.15,.4,.8,1.5,9999])):
            l,delta=m['prices'].T
            mask=valid&(l>=lo)&(l<hi)&(delta>=a)&(delta<b)
            if not mask.any():
                bands.append([i,j,0,0,0,0,0,0,0]);continue
            v1=report('base',mask);v2=report('main',mask)
            bands.append([i,j,count(mask),count(mask&(fav==y)),v1['hit'],v2['hit'],v2['net'],v1['agree'],v2['agree']])
    assert sum(b[2] for b in bands)==count(valid)
    fail=(fav!=y)[valid]; q=1-m['pbase'][np.arange(len(y)),fav][valid]; est=m['failure'][valid]
    dscore={'observed':count(fail),'total':len(fail),'baseline_auc':auc(fail,q),'new_auc':auc(fail,est),
            'baseline_brier':float(np.mean((q-fail)**2)) if len(q) else None,'new_brier':float(np.mean((est-fail)**2)) if len(q) else None}
    extra={'week':bootstrap(weeks,(m['fmain']==y).astype(int)-ref),
           'main':pair_change(y,first,m['fmain']),'balanced':pair_change(y,first,m['fbalanced']),
           'drawTypes':[[v,count((g[:,0]==v)&(y==1)),count((g[:,0]==v)&(y==1)&(first==1)),count((g[:,0]==v)&(y==1)&(m['fmain']==1))] for v in [0,1,2,3]]}
    to_csv(ROOT/(group+'逐场.csv'),HEADER,rows_csv(rows,m,y,g))
    print(group,[(k,v['hit'],v['selected'],v['drawhit'],v['agreement'],v.get('ci')) for k,v in vals.items() if k in ('base','main','balanced')],flush=True)
    return dict(scores=vals,filters=cuts,bands=bands,sample=tab,failure=dscore,extra=extra)
def run():
    verify()
    for fn,sha in json.loads((ROOT/'预测锁定.json').read_text()).items():
        assert digest(D/fn)==sha
    ids=[{r['sid'] for r in read(D/(g+'清单.gz'))} for g in GROUPS]
    assert not set.union(*ids)&{r['sid'] for r in read(D/'开发参照.gz')}
    labels={r['sid']:r for r in read(HISTORY) if r['at']>='2026-10-01 12:00'}
    result={g:assess(g,labels) for g in GROUPS}
    result['重叠']=len(set.intersection(*ids))
    dump(ROOT/'检验结果.json',result)
    fields='n hit acc double cover coverage selected drawpct draws drawhit precision recall valid agree agreement oppose oppose_hit oppose_low_hit gain loss net logloss brier'.split()
    to_csv(ROOT/'方案总表.csv','样本 方案 场数 首选命中 首选命中率% 双选数 覆盖 总覆盖率% 首平 首平率% 平局实数 首平命中 首平准确率% 平局召回率% 可比较低赔 同低赔 同向率% 首选异于低赔 异向命中 同场低赔命中 改正 改错 净增 对数损失 布里尔分数'.split(),
         ([g,NAMES[k]]+[rec[t] for t in fields] for g in GROUPS for k,rec in result[g]['scores'].items()))
    bins=['<1.50','1.50至不足1.80','1.80至不足2.10','2.10至不足2.40','≥2.40']
    gaps=['<0.15','0.15至不足0.40','0.40至不足0.80','0.80至不足1.50','≥1.50']
    to_csv(ROOT/'低赔25档.csv','样本 最低初赔 绝对差值 场数 直接选低赔命中 原命中 新命中 净增 原同低赔 新同低赔'.split(),
           ([g,bins[b[0]],gaps[b[1]],*b[2:]] for g in GROUPS for b in result[g]['bands']))
if __name__=='__main__':
    with threadpool_limits(limits=1):
        for v in sys.argv[1:]:{'freeze':freeze,'score':run}[v]()
