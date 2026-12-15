"""同场回测并列出单月、同场及延时压力结果。"""
from query151 import *
MONTHS=['2026-10','2026-11','2026-12']

def locked(tag):
    path=TEMP/(tag+'.npz')
    if digest(path)!=rd(ROOT/'封存.json')['decisions'][tag]:
        raise ValueError('决策被修改')
    return dict(np.load(path))

def outcome_tables():
    cfg=load151()
    d,y=load_data()
    hold=d['at']>=HOLD
    ds=subset(d,hold)
    y=y[hold]
    res=locked('赛果')
    before=scoring.decision('赛果')
    assert np.array_equal(ds['sid'],res['sid']) and np.array_equal(ds['sid'],before['sid'])
    z=base.design(ds['p'],ds['opening'])
    dual=guard151.select(z,res['prob'],cfg['A']['choice'],guard151.guard())
    pick={'14.0':bot12.first(ds['p']),'15.0':before['first'],'分档版':res['first'],'限幅版':dual}
    prob={'14.0':ds['p'],'15.0':before['prob'],'分档版':res['prob'],'限幅版':res['prob']}
    stages={'总计':np.ones(len(y),bool)}
    levels=np.searchsorted(a.BOUNDS,z['low'],side='right')
    for i,key in enumerate(['<1.50','1.50—1.80','1.80—2.10','2.10—2.40','≥2.40']):
        stages[key]=levels==i
    for mo in MONTHS:
        stages[mo]=np.char.startswith(ds['at'],mo)
    for group in ('main','extra','new'):
        stages[group]=ds['cohort']==group
    table=[]
    summary={}
    for k,mask in stages.items():
        summary[k]={}
        for tag,first in pick.items():
            v=scoring.accuracy(y[mask],first[mask],prob[tag][mask],subset(res,mask))
            summary[k][tag]=v
            table.append([k,tag,v['n'],v['hit'],v['acc'],v['follow'],v['ll'],v['brier'],
                *[v[t][col] for t in ('draw','loss','no_win','away') for col in ('n','hit','precision','recall')]])
    writecsv(ROOT/'各档准确率.csv',['组别','版本','比赛','命中','准确率','低赔跟随率','对数损失','Brier',
        *[t+col for t in ['平局','低赔方输','低赔方不胜','客胜'] for col in ['选择数','命中数','准确率','召回率']]],table)
    writecsv(ROOT/'逐场验证.csv',['比赛ID','开球','赛事','主队','客队','有效公司数','最低平均初赔','最低项','主胜','平局','客胜',
        '概率最高项','14.0','15.0','15.1分档','15.1限幅','赛果'],
        ([ds['sid'][i],ds['at'][i],*ds['info'][i,:3],int(valid(ds['opening'][i:i+1]).sum()),z['low'][i],
          LABELS[z['f'][i]] if z['unique'][i] else '并列',*res['prob'][i],LABELS[res['prob'][i].argmax()],
          *[LABELS[u[i]] for u in pick.values()],LABELS[y[i]]] for i in np.lexsort([ds['sid'],ds['at']])))
    ci={}
    day=ds['day']
    for tag in ['分档版','限幅版']:
        first=pick[tag]
        ref=pick['15.0']
        ci[tag]=dict(acc=scoring.interval(day,y==first,stages['总计'],y==ref,stages['总计']),
          draw=scoring.interval(day,(y==1)&(first==1),first==1,(y==1)&(ref==1),ref==1),
          recall=scoring.interval(day,(y==1)&(first==1),y==1,(y==1)&(ref==1),y==1),
          new=int(sum((y==first)&(y!=ref))),lost=int(sum((y!=first)&(y==ref))))
    main=ds['cohort']=='main'
    return summary,ci,{key:v[main] for key,v in pick.items()},ds['sid'][main]

def profit_table(tag,first,ids):
    raw,lab=period(tag)
    h=raw['at']>=HOLD
    d=subset(raw,h)
    y=lab['y'][h]
    price=d['quotes'][:,0]
    ok=eligible(d['quotes'])
    sel=locked(tag)
    start=scoring.decision(tag)
    old14=np.load(B/(tag+'决策.npz'))
    assert np.array_equal(old14['sid'],raw['sid'])
    for data in [d,sel,start]:
        np.testing.assert_array_equal(ids,data['sid'])
    days=d['day']
    now=sel['pick']
    past=start['pick']
    def perf(p,pr=price,fee=.02):
        chosen=(p>=0)&ok&(pr>1.).all(1)
        gross=score14.pnl(np.where(chosen,p,-1),pr,y,fee)
        eq=np.r_[0,score14.daily(days,gross).cumsum()]
        count=int(chosen.sum())
        return dict(n=count,hit=int(sum((p==y)&chosen)),net=float(gross.sum()),
            roi=float(gross.sum()/count) if count else None,
            dd=float((np.maximum.accumulate(eq)-eq).max()) if count else None)
    options={k:perf(v) for k,v in first.items()}
    out={'报价':int(ok.sum()),'全部首选':options}
    for key,p in [('14.0',old14['pick'][h]),('15.0',past),('15.1',now)]:
        g=b.summary(d,y,p,MONTHS)
        idx=np.flatnonzero(p>=0)
        gain=score14.pnl(p,price,y)
        g['ci']=scoring.interval(days[idx],gain[idx],np.ones(len(idx)))
        g['cost5']=perf(p,fee=.05)
        paid=np.sort(gain[idx])
        g['best_win']=float(paid[-1])
        g['without_best_win']=float(paid[:-1].mean()) if len(idx)>1 else None
        g['by_pick']=[[int(sum(p==j)),float(gain[p==j].sum())] for j in range(3)]
        g['month_pick']=[[float(gain[(p==j)&np.char.startswith(d['at'],mo)].sum()) for j in range(3)] for mo in MONTHS]
        g['top3removed']=float(paid[:-3].mean()) if len(idx)>3 else None
        if tag=='临场':
            delay=lab['delay'][h]
            both=np.where((delay>1).all(1),p,-1)
            g['delaybase']=perf(both)
            g['delay']=perf(both,delay)
            g['combined']=perf(both,delay,.05)
        out[key]=g
    out['diff']=scoring.interval(days,score14.pnl(now,price,y),now>=0,score14.pnl(past,price,y),past>=0)
    for key,flag in [('共同',(now>=0)&(past>=0)),('仅15.0',(now<0)&(past>=0)),('仅15.1',(now>=0)&(past<0))]:
        out[key]={k:perf(np.where(flag,p,-1)) for k,p in [('15.0',past),('15.1',now)]}
    rows=[]
    gain=score14.pnl(now,price,y)
    for i in np.flatnonzero((now>=0)|(past>=0)):
        label=lambda flag:LABELS[flag] if flag>=0 else ''
        rows.append([ids[i],d['at'][i],d['day'][i],d['lg'][i],*price[i],label(past[i]),label(now[i]),label(y[i]),
                     gain[i] if now[i]>=0 else '',sel['score'][i,now[i]] if now[i]>=0 else ''])
    writecsv(ROOT/(tag+'模拟对照.csv'),['比赛ID','时间','午报日','赛事编号','主胜价','平局价','客胜价','15.0','15.1','赛果','15.1净额','15.1折后分'],rows)
    return out

if __name__=='__main__':
    s,ci,first,ids=outcome_tables()
    summary=dict(samples=s,ci=ci,prices={t:profit_table(t,first,ids) for t in TIMES})
    save(ROOT/'检验结果.json',summary)
    print(ci)
    print(summary['prices']['临场']['15.1'])
    print('全部首选',[(k,r['全部首选']) for k,r in summary['prices'].items()])
