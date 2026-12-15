"""模拟账本。信号和结算严格分开；不连接投注账户。"""
from bands8 import *
from predict import EU
REF='177'
COST=.02
POLICY={'ref':'固定公司达到门槛','first':'固定公司每场首选','fav':'固定公司每场最低初赔',
        'primary':'固定公司仅首选有优势','prior':'固定公司七代达到门槛','pool':'按固定公司顺序补位',
        'shop':'多公司最高报价敏感性','poolfit':'十月择优策略','without':'去阵容与成交','noXi':'去阵容','noMoney':'去成交',
        'pre':'临场仅早间模型','late':'临场加最近成交','retro':'临场再加回看名单'}
ORDER=list(EU)
def prices8(rows,mode='noon',source=None):
    data=np.zeros((len(rows),len(ORDER),3));stamp=np.full(data.shape[:2],'',dtype='<U25')
    delay=np.zeros_like(data);base=np.zeros((len(data),3));nc=np.zeros(len(data),int)
    for i,r in enumerate(rows):
        if mode=='live':
            end=datetime.fromisoformat(r['eu_fetched']).timestamp()
            book=r['snapshot'];later={}
        elif mode=='noon':
            end=clock_at(r['batch']+' 12:00')
            book=r['snapshot'];later={}
        else:
            v=source.get(r['sid'])
            if not v or 'pre' not in v:continue
            end=clock_at(r['at'])-900
            assert clock_at(v['cut'])==end and v['at']==r['at'] and end>clock_at(r['batch']+' 12:00')
            book=v['pre'];later=v['delay']
        assert end<=clock_at(r['at'])
        for code,quote in book.items():
            if code not in r['eu'] or code not in EU:continue
            j=ORDER.index(code)
            k=clock_at(quote[3]);age=(end-k)/3600
            assert (age>=0 if mode=='live' else age>0) and r['eu'][code][3]<=quote[3]
            odds=np.asarray(quote[:3]);over=(1/odds).sum()
            if age>(1 if mode=='near' else 6) or not (1.<=over<=1.16):continue
            assert 1<min(odds)<=max(odds)<=1000
            data[i,j]=odds;stamp[i,j]=quote[3]
            if code in later:
                q=later[code]
                assert quote[3]<=q[3] and clock_at(q[3])<end+300<clock_at(r['at'])
                delay[i,j]=q[:3]
        used=data[i,:,0]>0
        if used.any():
            inv=1/data[i,used]
            base[i]=(inv/inv.sum(1)[:,None]).mean(0)
        nc[i]=int(used.sum())
    return dict(data=data,time=stamp,delay=delay,market=base,n=nc)
def offer(q,mode):
    data=q['data']; n=len(data)
    if mode=='ref':j=np.full((n,3),ORDER.index(REF))
    elif mode=='pool':j=np.repeat(np.argmax(data[:,:,0]>0,axis=1)[:,None],3,axis=1)
    elif mode=='shop':j=np.argmax(data,axis=1)
    else:raise KeyError(mode)
    i=np.arange(n)[:,None];k=np.arange(3)
    return data[i,j,k],j
def decide8(q,p,mode='ref',min_ev=.03,focus=None,blend=0.,cap=8.,need=0):
    odds,book=offer(q,mode)
    i=np.arange(len(p))
    prob=np.where((q['n']>=max(3,need))[:,None],(1-blend)*p+blend*q['market'],p)
    ev=prob*(1+(odds-1)*(1-COST))-1.
    legal=(odds>1)&(odds<=cap)&(q['n']>=need)[:,None]
    best=(np.where(legal,ev,-np.inf)).argmax(1) if focus is None else focus
    course=legal[i,best]&(ev[i,best]>=min_ev)
    return np.where(course,best,-1),odds,book,ev,prob

def profit(q,pick,odds,cost=COST):
    chosen=pick>=0
    factor=np.where(chosen,odds[np.arange(len(pick)),pick],0.)
    assert (factor[chosen]>1).all()
    return np.where(chosen,np.where(q==pick,(factor-1)*(1-cost),-1.),0.)
def grid8():
    # 只用10月校验，冻结一个以日收益下限为指标的探索方案。若校验下限低于0，只记录模拟。
    d,y=fit_rows(load7());rows=[r for r in read(B/'赛前字段.gz') if VAL<=r['at']<LIMIT]
    with np.load(Z/'训练阵容.npz') as s:
        np.testing.assert_array_equal(d['sid'],s['sid'])
        d['core']=s['core'];d['prevxi']=s['prevxi']
    tr=d['at']<prior(VAL);val=d['at']>=VAL
    x=cut6(d,val);t=y[val]
    np.testing.assert_array_equal(x['sid'],[r['sid'] for r in rows])
    m=train(cut6(d,tr),y[tr],'noon')
    c=json.loads((P/'十月验证.json').read_text())['primary']
    p=predict8(x,m,c['scale'])
    q=prices8(rows);choices=[]
    days,ii=np.unique(x['days'],return_inverse=True)
    for mode,blend,ev,cap in product(['ref','pool'],[0.,.35],[0.,.03,.06],[5.,8.]):
        args=dict(mode=mode,min_ev=ev,blend=blend,cap=cap)
        pick,odds,*rest=decide8(q,p,**args)
        cash=profit(t,pick,odds); k=int((pick>=0).sum())
        z=np.bincount(ii,weights=cash,minlength=len(days))
        # 按全体机会计算，保留零交易日。
        lower=float(z.mean()-1.96*z.std(ddof=1)/np.sqrt(len(days)))
        choices.append(args|dict(tickets=k,net=float(z.sum()),roi=float(z.sum()/k) if k else None,
              lower=lower,active_days=int((np.bincount(ii,weights=pick>=0)>0).sum())))
    useful=[z for z in choices if z['tickets']>=60 and z['active_days']>=15]
    best=max(useful or choices,key=lambda z:z['lower'])
    plan=dict(when=now6(),primary=dict(mode='ref',min_ev=.03,cap=8.,blend=0.),cost=COST,book=REF,
          order=ORDER,until=LIMIT,rule='每场最多一个模拟单位。正午前6h内最后一笔、临场前1h内最后一笔更新，三项倒数和1至1.16。主方案固定177，扣除净赢额2%后估计回报率至少3%，十进制赔率不超过8。',grid=choices,selected=best,positive=bool(useful and best['lower']>0))
    save(P/'收益规则.json',plan);print('十月收益校验',best,plan['positive'],flush=True)
    return plan
def strategies8(d,out,q,plan,close=False):
    if close:
        return {name:decide8(q,out[tag][0],mode='pool',blend=.72,need=3) for name,tag in [('pre','noon'),('late','near'),('retro','scenario')]}
    p,b=out['noon'];s=plan['selected']
    return dict(ref=decide8(q,p,**plan['primary']),
        first=decide8(q,p,focus=b,cap=1000.,min_ev=-1.),
        fav=decide8(q,p,focus=d['prices'].argmin(1),cap=1000.,min_ev=-1.),
        primary=decide8(q,p,focus=b),
        prior=decide8(q,out['seven'][0]),pool=decide8(q,p,mode='pool'),
        shop=decide8(q,p,mode='shop',need=3),poolfit=decide8(q,p,**{k:s[k] for k in ['mode','min_ev','cap','blend']}),
        without=decide8(q,out['bare'][0]),noXi=decide8(q,out['noxi'][0]),noMoney=decide8(q,out['noflow'][0]))
if __name__=='__main__':grid8()
