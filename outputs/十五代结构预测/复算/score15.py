"""只读封存预测后结算。首选不含次选，模拟按单场固定1单位、按午报日累计。"""
from env15 import *
from query15 import load_models
import score14
from result15 import values

def decision(name):
    path=C/(name+'决策.npz')
    if digest(path)!=rd(G/'锁定.json')['decisions'][name]:
        raise ValueError('决策变动')
    return dict(np.load(path))

def fraction(num,den):
    return float(num/den) if den else None

def interval(day,num,den,num0=None,den0=None):
    days,ix=np.unique(day,return_inverse=True)
    rng=np.random.default_rng(151215)
    n=len(days)
    weights=rng.multinomial(n,np.ones(n)/n,size=5000)
    def calc(u,v):
        a=weights@np.bincount(ix,weights=u)
        b=weights@np.bincount(ix,weights=v)
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    x=calc(num,den)
    if num0 is not None:
        x-=calc(num0,den0)
    return np.nanquantile(x,[.025,.975]).tolist()

def accuracy(y,sel,prob,res):
    f=res['f']
    team=res['team']
    uniq=res['unique']
    loss=np.where(f==2,0,2)
    def perf(a,b):
        hit=int((a&b).sum())
        return dict(n=int(a.sum()),events=int(b.sum()),hit=hit,precision=fraction(hit,a.sum()),recall=fraction(hit,b.sum()))
    return dict(n=len(y),hit=int(sum(sel==y)),acc=float(np.mean(sel==y)),
        draw=perf(sel==1,y==1),away=perf(sel==2,y==2),home=perf(sel==0,y==0),
        loss=perf(team&(sel==loss),team&(y==loss)),no_win=perf(team&(sel!=f),team&(y!=f)),
        follow=fraction(sum(uniq&(sel==f)),sum(uniq)),ll=float(-np.log(values(prob,y)).mean()),
        brier=float(np.sum((prob-np.eye(3)[y])**2,axis=1).mean()))

def label(i):
    return LABELS[i] if i>=0 else ''

def run():
    load_models()
    score14.check_lock()
    d,y=load_data()
    test=d['at']>=HOLD
    y=y[test]
    s=subset(d,test)
    z=decision('赛果')
    assert np.array_equal(s['sid'],z['sid'])
    p=s['p']
    a14=bot12.first(p)
    a15=z['first']
    at=s['at']
    day=s['day']
    lo=z['low']
    ones=np.ones(len(y),bool)
    masks={'总计':ones,'主组':s['cohort']=='main','扩展':s['cohort']=='extra','另组':s['cohort']=='new',
           **{f'{m}月':np.char.startswith(at,'2026-'+str(m)) for m in [10,11,12]},
           '不足1.50':lo<1.5,'1.50—1.80':(lo>=1.5)&(lo<1.8),'1.80—2.10':(lo>=1.8)&(lo<2.1),
           '2.10—2.40':(lo>=2.1)&(lo<2.4),'至少2.40':lo>=2.4}
    results={}
    groups=[]
    for k,m in masks.items():
        row={}
        for nm,first,prob in [('十四代',a14,p),('十五代',a15,z['prob']),('市场综合',z['market'].argmax(1),z['market'])]:
            v=accuracy(y[m],first[m],prob[m],subset(z,m))
            row[nm]=v
            groups.append([k,nm,v['n'],v['hit'],v['acc'],v['follow'],v['ll'],v['brier'],
                *[v[b][key] for b in ['draw','away','loss','no_win'] for key in ['n','hit','precision','recall']]])
        results[k]=row
    writecsv(G/'分期与分档.csv',['样本','版本','场数','命中','首选准确率','与低赔一致','对数损失','Brier',
        *[key+b for key in ['首选平局','首选客胜','低赔方直接输','低赔方不胜'] for b in ['选择','命中','命中率','召回率']]],groups)
    ci={'acc':interval(day,(a15==y),ones,(a14==y),ones),
        'draw':interval(day,(a15==1)&(y==1),a15==1,(a14==1)&(y==1),a14==1),
        'follow':interval(day,(a15==z['f'])&z['unique'],z['unique'],(a14==z['f'])&z['unique'],z['unique']),
        'logloss':interval(day,np.log(values(p,y)/values(z['prob'],y)),ones)}
    team=z['team']
    loss=np.where(z['f']==2,0,2)
    risk=z['heads'][:,2]
    bins=[]
    for l,h in [(0,.15),(.15,.20),(.20,.25),(.25,.30),(.30,.35),(.35,1.)]:
        m=team&(risk>=l)&(risk<h)
        if m.any():
            bins.append([l,h,int(sum(m)),float(risk[m].mean()),int(sum(m&(loss==y))),float((loss[m]==y[m]).mean())])
    writecsv(G/'低赔失利专项.csv',['风险下限含','风险上限不含','样本数','模型均值','实际失利数','实际失利率'],bins)
    writecsv(G/'赛果逐场.csv',['比赛ID','开球','午报日','分组','赛事','主队','客队','有效初赔公司数','最低平均初赔','低赔方向','相对平赔R',
        '十四主胜','十四平局','十四客胜','十四首选','十五主胜','十五平局','十五客胜','十五概率最高项','十五首选',
        '平局专项','非平时客胜专项','低赔方直接输专项','实际','十四命中','十五命中'],
        ([s['sid'][i],at[i],day[i],s['cohort'][i],*s['info'][i,:3],int(sum(s['opening'][i,:,0]>1)),lo[i],
          label(z['f'][i]) if z['unique'][i] else '并列',z['R'][i],*p[i],label(a14[i]),*z['prob'][i],
          label(z['prob'][i].argmax()),label(a15[i]),*z['heads'][i,:2],risk[i] if team[i] else '',
          label(y[i]),int(a14[i]==y[i]),int(a15[i]==y[i])] for i in np.lexsort((s['sid'],at))))
    record=dict(results=results,interval=ci,risk=bins,added=int(sum((a15==y)&(a14!=y))),lost=int(sum((a15!=y)&(a14==y))))
    print('总计',results['总计'],ci)
    main=masks['主组']
    profit={}
    monthly=[]
    for tag in TIMES:
        big,lab=period(tag)
        use=big['at']>=HOLD
        ds=subset(big,use)
        yy=lab['y'][use]
        q=ds['quotes'][:,0]
        can=eligible(ds['quotes'])
        dec=decision(tag)
        baseline=np.load(B/(tag+'决策.npz'))
        assert np.array_equal(ds['sid'],dec['sid']) and np.array_equal(ds['sid'],s['sid'][main])
        assert np.array_equal(big['sid'],baseline['sid']) and np.array_equal(yy,y[main])
        first=a14[main]
        pick=dec['pick']
        prior=baseline['pick'][use]
        meta=dict(A=first,low=np.where(z['unique'][main],z['f'][main],-1))
        def result(sel,m=can,price=q,cost=.02):
            return score14.results(sel,price,yy,ds['day'],m,meta,cost,ci=bool(((sel>=0)&m).any()))
        out=dict(priced=int(can.sum()))
        for name,sel in [('十四首选',first),('十五首选',a15[main]),('十四机会',prior),('十五机会',pick),
                         ('同场十四首选',np.where(pick>=0,first,-1)),('同场十五首选',np.where(pick>=0,a15[main],-1))]:
            out[name]=result(sel)
            for month in [10,11,12]:
                mask=can&np.char.startswith(ds['at'],'2026-'+str(month))
                v=result(sel,mask)
                monthly.append([tag,name,month,v['n'],v['right'],v['accuracy'],v['net'],v['roi'],v['dd']])
        out['成本5%']=result(pick,cost=.05)
        if tag=='临场':
            delay=lab['delay'][use]
            avail=can&(delay>1).all(1)
            out['延迟同场原价']=result(pick,avail)
            out['延后5分钟']=result(pick,avail,delay)
        out['收益率差异区间']=interval(ds['day'],score14.pnl(pick,q,yy),pick>=0,score14.pnl(prior,q,yy),prior>=0)
        profit[tag]=out
        net=score14.pnl(pick,q,yy)
        writecsv(G/(tag+'机会逐场.csv'),['比赛ID','开球','午报日','赛事','主队','客队','可计价',
            '主胜价','平局价','客胜价','十四机会','十五限额前','十五机会','实际','模拟净额','主胜折后','平局折后','客胜折后'],
            ([ds['sid'][i],ds['at'][i],ds['day'][i],*info[:3],int(can[i]),
              *(q[i] if can[i] else ['']*3),label(prior[i]),label(dec['raw'][i]),label(pick[i]),label(yy[i]),
              net[i] if pick[i]>=0 else '',*(dec['score'][i] if can[i] else ['']*3)] for i,info in enumerate(s['info'][main])))
        print(tag, {k:[v['n'],v['roi'],v['dd']] for k,v in out.items() if isinstance(v,dict)})
    writecsv(G/'净收益按月.csv',['时点','策略','月份','入选','命中','命中率','净收益','净收益率','最大回撤'],monthly)
    save(G/'回测.json',dict(**record,profit=profit))
if __name__=='__main__':
    run()
