"""赛前历史角色、近期阵容和成交的增量特征。新抽样与旧样本分别装配。"""
from prep7 import *
from collections import deque
from signals6 import attach,tech,recent_tech,lagged,squad,recent_squad,snapshots,matched,with_ids
from cash6 import clock_at
from base6 import recent

def band(d):
    lo=np.round(d['prices'].min(1),10)
    return (lo>=1.5)&(lo<1.8)
def extra_inputs():
    rows=list(read(B/'新抽入选.gz'))
    assert rows and not set(load6()['sid'])&{r['sid'] for r in rows}
    x=recent(rows)
    options=forecast(x,verified())
    p,b=mix(x,options)
    x.update(five=b,prob=p,robust=options['primary'][0],group=np.array(['新抽']*len(b)))
    assert all(set(r).isdisjoint({'y','hg','ag','target'}) for r in rows)
    assert np.all(x['n']>=5)
    np.savez_compressed(B/'新抽基础.npz',**x)
    print('新抽',len(rows),'专项',int(band(x).sum()),flush=True)
def role_history(targets):
    # 仅用此前比赛赛历上的让球和总进球线衡量历史角色。
    past={r[0]:r[-2:] for r in read(D/'过往半场与赛历.gz') if r[-1] is not None and r[-2] is not None}
    pool=defaultdict(lambda:deque(maxlen=45))
    def provide():
        for r in read(HISTORY):
            if r['sid'] not in past or r['at']<'2024-01-01':continue
            h,g=past[r['sid']]
            if abs(h)>5 or not 1.25<=g<=7.:continue
            t=hour(r['at'])
            goal=r['hg']-r['ag']
            eq=.255*(2.75/g)**.62*math.exp(-.57*h*h/g)
            fav=1./(1.+math.exp(-1.36*h*math.sqrt(2.75/g)))
            yield t,r['sid'],r['lg'],r['home'],r['away'],goal,h,g,eq,(1-eq)*fav,(1-eq)*(1-fav)
    seq=provide();item=next(seq,None);data=[]
    for row in targets:
        t=hour(row['at'])
        while item is not None and item[0]<=t-32:
            z,sid,lg,h,a,goal,line,total,draw,host,opp=item
            for role,name,sg,win,loss in [(0,h,1,host,opp),(1,a,-1,opp,host)]:
                result=goal*sg
                pool[lg,name].append((z,sid,role,line*sg,total,(result<0)-loss,(result==0)-draw,
                      (result>0)-win,max(-3,min(3,result-line*sg)),int(result<=-2),int(result==0)))
            item=next(seq,None)
        both=[]
        for j,side in enumerate(('home','away')):
            a=[u for u in pool[row['lg'],row[side]] if u[0]>t-540*24]
            assert all(u[1]!=row['sid'] and u[0]<=t-32 for u in a)
            if not a:both.append(np.zeros(22));continue
            v=np.array(a);w=np.exp((v[:,0]-t)/(165*24))*(.6+.4*(v[:,2]==j))
            def group(bias):
                b=w*bias
                return np.r_[b.sum()/(7.+b.sum()),b@v[:,5:11]/(7.+b.sum())]
            both.append(np.r_[group(np.exp(-((v[:,3]-.7)/.55)**2)),group(np.exp(-((v[:,3]+.7)/.55)**2)),
                              group(np.exp((v[:,0]-t)/(38*24))),v[-1,0]])
        data.append(both)
    return np.asarray(data)

def cash7(r,trades):
    e=trades.get(r['sid'])
    if e is None:return np.zeros(20)
    cutoff=clock_at(r['batch']+' 12:00')
    assert e['end']==cutoff and e['start']==cutoff-48*3600 and cutoff<=clock_at(r['at'])
    if not e['fills']:return np.r_[1.,np.zeros(19)]
    tm,k,d,amount=np.array(e['fills']).T
    assert ((e['start']<=tm)&(tm<cutoff)&(amount>=9.999)).all()
    assert np.isin(d,[-1,1]).all() and np.isin(k,[0,1,2]).all()
    def agg(select):
        val=np.sqrt(np.minimum(amount[select],10000))
        return np.bincount(k[select].astype(int),d[select]*val,minlength=3)/(80+val.sum())
    early=tm<cutoff-24*3600;late=agg(~early)
    return np.r_[1,len(k),sum(amount),early.sum(),(~early).sum(),agg(tm<cutoff),late,late-agg(early),
        np.bincount(k.astype(int),amount*d,minlength=3),np.bincount(k.astype(int),amount,minlength=3)]
def sources7():
    a=list(read(L/'先前首发伤停.gz'))+list(read(B/'先前首发伤停.gz'))
    assert len(a)==len({x['sid'] for x in a})
    squad_data=with_ids(a)
    cash={x['sid']:x for x in read(L/'午前市场成交.gz')}
    extended={x['sid']:x for x in read(B/'扩展成交.gz')}
    for sid,item in extended.items():
        if sid in cash:assert cash[sid]['slug']==item['slug'] and cash[sid]['end']==item['end']
    cash.update(extended)
    return squad_data,cash,set(extended)
def assemble_base():
    old=list(read(L/'统一赛前.gz'))
    fresh=list(read(B/'新抽入选.gz'))
    a=load6()
    with np.load(B/'新抽基础.npz') as v:b=dict(v)
    assert np.array_equal(b['sid'],[z['sid'] for z in fresh])
    assert len(set(a['sid'])&set(b['sid']))==0
    techs=with_ids(list(read(D/'技术全期.gz'))+list(read(L/'补充技术.gz')))
    b['att'],b['techtime']=lagged(fresh,techs,tech,recent_tech,195)
    fpl={r['batch']:r for r in read(L/'午前英超出勤.gz')}
    b['fpl']=np.asarray([snapshots(z,fpl) for z in fresh]);b['changes']=matched(fresh)
    rows=old+fresh
    order=np.array(sorted(range(len(rows)),key=lambda i:(rows[i]['at'],rows[i]['sid'])))
    rows=[rows[i] for i in order]
    assert set(a)-set(b)=={'xi','xitime','cash'},set(a)-set(b)
    d={k:np.concatenate((a[k],b[k]),0)[order] for k in sorted(set(a)&set(b))}
    d['role']=role_history(rows)
    assert np.array_equal(d['sid'],[r['sid'] for r in rows])
    keep=['sid','at','lg','league','home','away','eu','ah','ou','snapshot','batch']
    write(B/'赛前字段.gz',[{k:r[k] for k in keep} for r in rows])
    np.savez_compressed(B/'联合基础.npz',**d)
    print('基础特征',len(rows),flush=True)
def assemble():
    rows=list(read(B/'赛前字段.gz'))
    a=load6()
    squad_data,cash,extended=sources7()
    xi,ti=lagged(rows,squad_data,squad,recent_squad,160)
    d=dict(xi=xi,xitime=ti,cash=np.array([cash7(r,cash) for r in rows]),small=np.array([r['sid'] in extended for r in rows]),
           sid=np.array([r['sid'] for r in rows]))
    np.savez_compressed(B/'阵容与资金.npz',**d)
    d=load7()
    assert np.array_equal(a['sid'],d['sid'][d['group']!='新抽'])
    for mask in (d['at']<LIMIT,d['at']>=TEST,band(d)&(d['at']>=TEST)):
        part=cut6(d,mask)
        print('样本',int(mask.sum()),{k:int(v.sum()) for k,v in coverage(part).items()})
def load7():
    with np.load(B/'联合基础.npz') as p,np.load(B/'阵容与资金.npz') as q:
        np.testing.assert_array_equal(p['sid'],q['sid'])
        return dict(p)|dict(q)
if __name__=='__main__':
    for op in sys.argv[1:]:{'new':extra_inputs,'base':assemble_base,'add':assemble}[op]()
