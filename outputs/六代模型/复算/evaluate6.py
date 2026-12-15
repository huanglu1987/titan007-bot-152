"""只打分，不在检验集重新估计策略或模型。"""
from plan6 import *
from evaluate import stats,intervals,count,pct
from odds_bands import describe,PRICE_BANDS,DIST_BANDS
from judge import to_csv
from itertools import chain
from scipy.stats import binomtest

def check_prediction():
    b=json.loads((S/'预测锁定.json').read_text())
    assert b['model']==digest(S/'模型锁定.json') and digest(L/'检验预测.npz')==b['signature']
    get_lock()
    d=testset()
    with np.load(L/'检验预测.npz') as a:
        np.testing.assert_array_equal(d['sid'],a['sid'])
        opts={k:(a[k],a[k+'_pick']) for k in NAMES6}
    rows=[r for r in read(L/'统一赛前.gz') if r['at']>=TEST]
    np.testing.assert_array_equal(d['sid'],[r['sid'] for r in rows])
    return d,opts,rows

def results(rows):
    byid={r['sid']:r for r in rows}
    goal={}
    for r in chain(read(HISTORY),read(L/'末两日赛果.gz')):
        t=byid.get(r['sid'])
        if t is None:continue
        assert all(t[k]==r[k] for k in ['at','home','away','lg'])
        score=(r['hg'],r['ag'])
        assert goal.get(r['sid'],score)==score and min(score)>=0
        goal[r['sid']]=score
    assert len(goal)==len(rows)
    a=np.array([goal[r['sid']] for r in rows])
    return a,(1+np.sign(a[:,1]-a[:,0])).astype(int)

def alert(d,prob,mask,strata=False):
    i,f,u,v=view(d)
    score=prob[i,u]
    ix=np.flatnonzero(mask&v)
    key=d['days']
    if strata:
        band=np.digitize(d['prices'].min(1),[1.5,1.8,2.1,2.4])
        key=np.char.add(key,band.astype('U1'))
    picked=np.zeros(len(i),bool)
    for code in np.unique(key[ix]):
        sub=ix[key[ix]==code]
        n=int(.15*len(sub)+.5)
        chosen=np.lexsort((d['sid'][sub],-score[sub]))[:n]
        picked[sub[chosen]]=True
    return picked
def measures(d,y,p,first,mask,base):
    use=np.flatnonzero(mask)
    s=stats(y[use],d['fav'][use],p[use],first[use],base[use])
    i,f,u,v=view(d)
    valid=mask&v; pos=(first==u)&valid; loss=(y==u)&valid; fail=(y!=f)&valid
    flip=(first!=f)&valid
    def ratio(a,b):return pct(count(a&b),count(b))
    return s|dict(teams=count(valid),lost=count(loss),lost_rate=ratio(loss,valid),
        fails=count(fail),failed=ratio(fail,valid),pick_opp=count(pos),hit_opp=count(pos&loss),
        precision_opp=ratio(loss,pos),recall_opp=ratio(pos,loss),warn_fail=count(flip),hit_fail=count(flip&fail),
        prec_fail=ratio(fail,flip),rec_fail=ratio(flip,fail),auc=auc6(p[i,u][valid],loss[valid]),
        brierloss=float(np.mean((p[i,u][valid]-loss[valid])**2)) if valid.any() else None,
        brierdraw=float(np.mean((p[use,1]-(y[use]==1))**2)))
def boot(days,parts):
    keys,j=np.unique(days,return_inverse=True)
    m=np.column_stack([np.bincount(j,weights=x) for x in parts])
    samples=np.random.default_rng(260213).multinomial(len(keys),np.full(len(keys),1./len(keys)),20000)
    a,b,c,d=(samples@m).T
    ok=(b>0)&(d>0)
    if not ok.any():return None
    return np.round(100*np.quantile(a[ok]/b[ok]-c[ok]/d[ok],[.025,.975]),4).tolist()
def warnings(d,y,opts,mask,strata=False):
    i,f,u,v=view(d)
    loss=(y==u)&v&mask;total=count(loss)
    flags={k:alert(d,p,mask,strata) for k,(p,_) in opts.items()}
    assert len(set(count(a) for a in flags.values()))==1
    base=flags['five']
    res={}
    for k,flag in flags.items():
        n=count(flag);z=count(flag&loss)
        res[k]=dict(n=n,real=total,hits=z,precision=pct(z,n),recall=pct(z,total),unique=count(flag&~base),
            gain=count(flag&loss&~base),miss=count(base&loss&~flag))
    if len(set(d['days'][mask]))>=7 and count(base)>0:
        res['six']['ci']=boot(d['days'][mask],[a[mask] for a in (flags['six']&loss,flags['six'],base&loss,base)])
    return res
def scope(d):
    fresh=d['at']>=OUT
    archive=d['group']=='存档'
    assert (fresh==(d['group']=='新期')).all()
    return {'主样本':~archive,'全部检验':np.ones(len(fresh),bool),'前40天抽样':(~fresh)&(~archive),'新两日':fresh,'额外存档':archive}
def cov6(d):
    c=coverage(d)
    c['首发或英超出勤']=c['过往首发']|c['英超出勤']
    c['伤停或英超出勤']=c['既往伤停']|c['英超出勤']
    c['新增资料任一']=c['射正']|c['过往首发']|c['英超出勤']|c['至少三笔']
    c['首发和xG及成交']=c['过往首发']&c['预期进球']&c['至少三笔']
    c['含英超当期出勤四类同有']=c['首发和xG及成交']&c['英超出勤']
    return c
def panel(d,y,opts,mask):
    b=d['five'];p,new=opts['six']
    def data(a,keys=NAMES6):
        return {k:measures(d,y,*opts[k],a,b) for k in keys} if a.any() else {}
    all_score=data(mask)
    day=d['days'][mask]
    ci={}
    if len(set(day))>=7:
        for k in ['five','base','odds','core']:
            ci[k]=intervals(day,y[mask],d['fav'][mask],opts[k][1][mask],new[mask])
        ci['five']['byweek']=intervals(day,y[mask],d['fav'][mask],b[mask],new[mask],weekly=True)
        i,f,u,v=view(d)
        denom=(v&(y==u))
        diff=[(new==u)&denom,denom,(b==u)&denom,denom]
        ci['five']['recall_opp']=boot(day,[a[mask] for a in diff])
    summary=all_score['six']
    changed=summary['gain']+summary['loss']
    summary['pairedP']=float(binomtest(summary['gain'],changed).pvalue) if changed else None
    quick=['odds','base','five','six']
    bits=np.array([describe(x)[-2:] for x in d['prices']])
    parts={}
    for j,series in enumerate([PRICE_BANDS,DIST_BANDS]):
        parts[['低赔','差距'][j]]={name:data(mask&(bits[:,j]==name),quick) for name in series}
    splits={'5家':d['n']==5,'6至7家':(d['n']>=6)&(d['n']<8),'8家及以上':d['n']>=8}
    parts['公司']={name:data(mask&mm,quick) for name,mm in splits.items()}
    parts['月份']={k:data(mask&np.char.startswith(d['days'],k),quick) for k in sorted({x[:7] for x in day})}
    cov=cov6(d)
    parts['资料']={name:data(mask&mm) for name,mm in cov.items()}
    parts['资料']['四类均无']=data(mask&~cov['新增资料任一'])
    parts['改判']={name:data(mask&mm,quick) for name,mm in {
        '全部改变':b!=new,'改为平局':(b!=1)&(new==1),'取消平局':(b==1)&(new!=1),'主客互换':(b!=1)&(new!=1)&(b!=new)}.items()}
    ledger=[]
    for day0 in sorted(set(day)):
        m=mask&(d['days']==day0)
        ledger.append(dict(day=day0,n=count(m),five=count(m&(b==y)),six=count(m&(new==y)),
              new_draw=count(m&(new==1)),hit_draw=count(m&(new==1)&(y==1))))
    warn=warnings(d,y,opts,mask)
    warnlow=warnings(d,y,opts,mask&(d['prices'].min(1)<1.8))
    band=warnings(d,y,opts,mask,True)
    return dict(scores=all_score,days=len(set(day)),parts=parts,confidence=ci,warn=warn,warnlow=warnlow,
                equal=band,ledger=ledger,volume=int(d['cash'][mask,1].sum()),leagues=len(set(d['lg'][mask])))
def write_table(rows,d,y,goals,opts):
    header=['比赛ID','午报日','开球北京时间','分组','主样本','赛事','主队','客队','有效欧赔','亚盘','胜初赔均值','平初赔均值','负初赔均值',
        '最低项','最低均赔','次低差','低赔档','差距档','比分','赛果','低赔方直接输球','3.1首选','五代补充首选','六代首选','六代命中',
        '六代主胜P','六代平P','六代客胜P','五代低赔方输球P','六代低赔方输球P','初赔预警','五代预警','六代预警','预警范围',
        '主队近况场数','客队近况场数','主射正均值','客射正均值','主xG均值','客xG均值','主xGA均值','客xGA均值',
        '主队历史首发场数','客队历史首发场数','主上次轮换','客上次轮换','主上场伤情折算','客上场伤情折算','主上场停赛折算','客上场停赛折算',
        '主FPL伤停疑比例','客FPL伤停疑比例','成交市场匹配','合格成交笔数','早24小时笔数','晚24小时笔数','主动支持差额主','主动支持差额平','主动支持差额客',
        '前后段主方向变化','前后段平方向变化','前后段客方向变化','初赔到午前可比公司数']
    for k in list(NAMES6)[4:]:header.append(NAMES6[k]+'首选')
    i,f,u,v=view(d); main=scope(d)['主样本'];cov=cov6(d)
    signs={k:np.where(main,alert(d,opts[k][0],main),alert(d,opts[k][0],~main)) for k in ('odds','five','six')}
    games=[]
    for j,r in enumerate(rows):
        q=d['prices'][j]
        lo,_,_,gap,band,spread=describe(q)
        p=opts['six'][0][j];z=opts['six'][1][j]
        def pair(key,k,present):
            return [round(float(a),5) for a in d[key][j,:,k]] if cov[present][j] else ['','']
        s=d['cash'][j]
        line=[int(d['sid'][j]),d['days'][j],d['at'][j],d['group'][j],int(main[j]),r['league'],r['home'],r['away'],
            int(d['n'][j]),int(d['count'][j]),*np.round(q,6),LABELS[d['fav'][j]] if d['fav'][j]>=0 else '并列',lo,gap,band,spread,
            f'{goals[j,0]}-{goals[j,1]}',LABELS[y[j]],int(u[j]==y[j]) if v[j] else '',LABELS[d['base'][j]],LABELS[d['five'][j]],LABELS[z],int(z==y[j]),
            *np.round(p,7),round(float(d['prob'][j,u[j]]),7) if v[j] else '',round(float(p[u[j]]),7) if v[j] else '',
            *[int(m[j]) if v[j] else '' for m in signs.values()],'主样本' if main[j] else '额外存档',
            *d['att'][j,:,0].astype(int),*pair('att',3,'射正'),*pair('att',6,'预期进球'),*pair('att',7,'预期进球'),
            *d['xi'][j,:,0].astype(int),*pair('xi',1,'过往首发'),*pair('xi',8,'过往首发'),*pair('xi',11,'过往首发'),
            *pair('fpl',4,'英超出勤'),int(s[0]),*([int(s[k]) for k in (1,3,4)] if s[0] else ['']*3),
            *(np.round(s[14:17],4) if s[1] else ['']*3),*(np.round(s[11:14],6) if cov['两段均有成交'][j] else ['']*3),
            int(round(d['n'][j]*d['observed'][j]))]
        line.extend(LABELS[opts[k][1][j]] for k in list(NAMES6)[4:])
        games.append(line)
    to_csv(S/'逐场检验.csv',header,games)
def main():
    d,opts,rows=check_prediction()
    goals,y=results(rows)
    d['lg']=np.array([r['lg'] for r in rows])
    output={'time':now6(),'lock':digest(S/'预测锁定.json'),'names':NAMES6,'panels':{}}
    for scope_name,mask in scope(d).items():
        v=output['panels'][scope_name]=panel(d,y,opts,mask)
        for k in ('odds','base','five','six','top','wide','core'):
            x=v['scores'][k]
            print(scope_name,k,x['hit'],x['n'],round(x['acc'],3),x['hit_draw'],x['selected'],x['hit_opp'],x['pick_opp'],v['warn'][k]['hits'],flush=True)
    save(S/'回测结果.json',output)
    write_table(rows,d,y,goals,opts)
    print('已评分',output['time'])
if __name__=='__main__':main()
