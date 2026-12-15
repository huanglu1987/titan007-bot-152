"""本机双模型研究入口。仅生成查询文件，不写入正式预测、既有实测账本或推送。"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from collections import Counter
from returns14 import *

def weights(tag):
    h=rd(F/'模拟封存.json')
    p=F/'权重'/(tag+'.json')
    if digest(F/'方案.json')!=h['rule'] or digest(p)!=h['periods'][tag]['model']:
        raise ValueError('机会模型文件与封存不符')
    if digest(F/'复算/returns14.py')!=rd(F/'方案.json')['code']['returns14.py']:
        raise ValueError('机会模型代码已变化')
    return rd(p)

def clean(rows):
    out=[];seen=set()
    for r in sorted(rows,key=lambda r:(r['at'],r['sid'])):
        if r['sid'] in seen:raise ValueError('同批重复比赛')
        seen.add(r['sid'])
        row={k:r[k] for k in (*bot12.FIELDS,'sid','league','eu','eu_fetched','forecast_at','pre','money') if k in r}
        bot11.opening(row,predict.valid_euro(row))
        if len(row['eu'])>=5:out.append(row)
    return out

def matrix(rows):
    opening=np.zeros((len(rows),len(CODES),3))
    for i,r in enumerate(rows):
        for key,v in r['eu'].items():opening[i,CODES.index(key)]=v[:3]
    return opening

def forecast(x,opening,version):
    b,_=bot12.load()
    raw,h,a=[v.inplace_predict(x).astype(float) for v in b]
    anchor=bot12.combine(raw,np.column_stack((h,a)))
    if version=='12.0':return anchor,bot12.first(anchor)
    if version!='13.1':raise ValueError('未知的赛果版本')
    from compare13 import load_model,predict13
    res=predict13(load_model(True),x,anchor,opening)
    return res['probs'],res['first']

def captured(r):
    return datetime.fromisoformat(r['eu_fetched']).timestamp()

def window(r,replay=False):
    if not r.get('eu_fetched'):return ''
    t=captured(r);kick=clock(r['at']);noon=clock(r['batch']+' 12:00')
    if t>=kick:return ''
    if 600<=kick-t<=1200 and t>noon and kick-900>noon:return '临场'
    if 0<=noon-t<=(3600 if replay else 300) and kick>noon:return '午间'
    return ''

def snapshot(rows,x,opening,tag):
    quotes=np.zeros_like(opening);age=np.zeros(opening.shape[:2]);activity=np.zeros((len(rows),3))
    for i,r in enumerate(rows):
        seen=captured(r)
        target=clock(r['batch']+' 12:00') if tag=='午间' else seen
        for key,v in r.get('pre',{}).items():
            if key not in r['eu'] or len(v)!=4 or not v[3] or v[3]<r['eu'][key][3]:continue
            qt=clock(v[3]);delta=(target-qt)/60
            if not (qt<=seen and 0<delta<=60):continue
            if not min(v[:3])>1. or not 1.<=sum(1./a for a in v[:3])<=1.16:continue
            col=CODES.index(key);quotes[i,col]=v[:3];age[i,col]=delta
        ent=r.get('money')
        if tag=='临场' and ent and ent['sid']==r['sid']:
            recv=datetime.fromisoformat(ent['captured_at']).timestamp()
            if seen-300<=ent['end']<=recv<=seen:activity[i]=turnover(ent)
    return dict(x=x,opening=opening,quotes=quotes,age=age,activity=activity,
        at=np.array([r['at'] for r in rows]),day=np.array([r['batch'] for r in rows]),
        sid=np.array([r['sid'] for r in rows]),lg=np.array([r['lg'] for r in rows]))

def opportunities(rows,x,opening,replay=False):
    # 独立接口。预先筛除不在观察时间内的报价。手动查询限额仅对当次批次有效。
    tags=np.array([window(r,replay) for r in rows])
    out=[dict(timing='',status='不在观察时段',direction='',price='',est=['']*3,score=['']*3,peers='',activity='') for _ in rows]
    for tag in TIMES:
        ids=np.flatnonzero(tags==tag)
        if not len(ids):continue
        group=[rows[i] for i in ids]
        d=snapshot(group,x[ids],opening[ids],tag)
        est=apply(d,weights(tag))
        can=eligible(d['quotes']);n=valid(d['quotes'][:,1:]).sum(1)
        raw,pick=allocate(d,est['score'],SIGNAL_HURDLE,tag)
        for j,i in enumerate(ids):
            val=out[i];k=pick[j]
            status='缺同期报价' if not can[j] else '未过门槛' if raw[j]<0 else '批内限额跳过' if k<0 else '模拟候选'
            val.update(timing=tag,status=status,peers=int(n[j]),activity=int(d['activity'][j,1]) if d['activity'][j,0] else '')
            if can[j]:val.update(est=est['est'][j].tolist(),score=est['score'][j].tolist())
            if k>=0:val.update(direction=LABELS[k],price=float(d['quotes'][j,COL,k]))
    return out

def run(history,rows,version='12.0',replay=False):
    rows=clean(rows)
    if not rows:return []
    if rows[0]['at']<HOLD:raise ValueError('早于封存权重适用日期，请使用分期程序')
    x=bot12.matrix(history,rows);op=matrix(rows)
    prob,first=forecast(x,op,version)
    try:side=opportunities(rows,x,op,replay)
    except (ValueError,OSError,KeyError,TypeError,AssertionError) as exc:
        print('机会模型不可用，保留赛果。',type(exc).__name__,str(exc)[:100])
        side=[dict(timing='',status='机会模型不可用',direction='',price='',est=['']*3,score=['']*3,peers='',activity='') for _ in rows]
    result=[]
    for i,r in enumerate(rows):
        result.append(dict(sid=r['sid'],at=r['at'],league=r['league'],home=r['home'],away=r['away'],n=len(r['eu']),
             captured=r.get('eu_fetched',''),version=version,prob=prob[i].tolist(),first=LABELS[first[i]],opportunity=side[i]))
    return result

def export(rows,path,source):
    with path.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.writer(file)
        w.writerow(['用途','比赛ID','开球时间','赛事','主队','客队','有效初赔','报价抓取','赛果版本','主胜概率','平局概率','客胜概率','赛果首选',
            '机会时点','参考公司','达标成交笔数','机会判断','模拟方向','对应报价','主胜净收益估算','平局净收益估算','客胜净收益估算','主胜折后','平局折后','客胜折后'])
        for r in rows:
            v=r['opportunity']
            w.writerow(map(csv_safe,[source,r['sid'],r['at'],r['league'],r['home'],r['away'],r['n'],r['captured'],r['version'],
                *predict.percentages(r['prob']),r['first'],v['timing'],v['peers'],v['activity'],v['status'],v['direction'],v['price'],*v['est'],*v['score']]))

def query(when,league,version):
    predict.CACHE=B/'研究查询缓存'
    start,stop=predict.parse_query(when)
    rows,issues,_=predict.fixtures(start,stop,league,refresh=True)
    if not rows:
        print('没有查到可确认的未开赛比赛。',issues);return
    hist,extra=predict.history_at(rows,rd(P/'model.json')['meta']['last_page'],predict.now())
    issues.extend(extra)
    near=[r for r in rows if 600<clock(r['at'])-datetime.now(ZONE).timestamp()<=1200]
    if near:
        money,extra=bot11.activity(near)
        issues.extend(extra)
        for row in near:
            if row['sid'] in money:row['money']=money[row['sid']]
    with ThreadPoolExecutor(3) as pool:
        tasks={pool.submit(predict.fetch_price,r,'eu',True):r for r in rows}
        for future in as_completed(tasks):
            r=tasks[future]
            try:
                data=future.result()
                r.update(eu=data['eu'],pre=data['pre'],eu_fetched=data['fetched'])
            except (OSError,ValueError,KeyError,TypeError) as exc:
                issues.append(str(r['sid'])+' '+type(exc).__name__)
    results=run(hist,[r for r in rows if r['at']>predict.now().strftime(predict.FMT)],version)
    now=predict.now()
    out=[r for r in results if r['at']>now.strftime(predict.FMT)]
    print('研究查询，赛程',len(rows),'合格',len(out),'场。',issues)
    if not out:return
    dest=F/'研究查询';dest.mkdir(exist_ok=True)
    path=dest/(now.strftime('%Y%m%d-%H%M%S-%f')+'.csv')
    export(out,path,'本机赛前研究 '+str(now)[:19])
    for r in out:
        v=r['opportunity']
        print(r['at'],r['league'],r['home'],r['away'],'赛果',r['first'],*predict.percentages(r['prob']),'机会',v['status'],v['direction'])
    print(path)
if __name__=='__main__':
    cli=argparse.ArgumentParser(description='双模型研究版，仅输出本机 CSV。')
    cli.add_argument('window',help='北京时间，如 明天 04:00 或 今天 22:00-02:00')
    cli.add_argument('--league',default='')
    cli.add_argument('--outcome',default='12.0',choices=['12.0','13.1'])
    args=cli.parse_args()
    query(args.window,args.league,args.outcome)
