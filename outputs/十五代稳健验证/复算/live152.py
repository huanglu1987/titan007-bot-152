"""在赛前并排锁定两版首选。只持有模拟记录，绝不发送或交易。"""
from env152 import *
import special152 as special
import risk152 as risk
import fcntl
import argparse

T=R.parents[1]/'work/v152'
L=R/'真实赛前'
J=L/'批次'
VERS=('15.1','15.2')
REVIEW='临场复核'

def readall():
    records=[]
    ids=set()
    for path in sorted(J.glob('20*/封存.json')):
        meta=rd(path)
        if meta['model']!=digest(R/'研究锁定.json'):
            raise ValueError('锁定版本变化')
        if 'review' in meta and any(digest(R/f)!=h for f,h in meta['review'].items()):
            raise ValueError('临场复核版本变化')
        p=path.parent/'决策.json'
        if digest(p)!=meta['files'][p.name]:
            raise ValueError('批次校验失败 '+path.parent.name)
        for r in rd(p):
            k=(r['sid'],r['tag'])
            if k in ids or not old.captured(r)<=datetime.fromisoformat(meta['sealed']).timestamp()<clock(r['at']):
                raise ValueError('重复或过期记录')
            ids.add(k)
            records.append(r)
    return records

def infer(rows,x,existing):
    cfg=params()
    models=prev.load_models()
    op=old.matrix(rows)
    p=bot12.from_matrix(x)[0]
    z=base.design(p,op)
    res=q.estimate(p,x,op,models,load151(),guard.guard())
    prob,first=special.infer(z,x,res['prob'],res['limited'],cfg['A'])
    records=[]
    for i,r in enumerate(rows):
        item={key:r[key] for key in ('sid','at','home','away','league','lg','eu_fetched','batch')}
        item.update(n=len(r['eu']),tag=old.window(r) or '早期',low=float(z['low'][i]),
                    fav=int(z['f'][i]) if z['unique'][i] else -1,price=None,peers=None,eligible=False,
                    activity=False)
        for j,version in enumerate(VERS):
            item[version]=dict(first=int([res['limited'],first][j][i]),prob=[res['prob'],prob][j][i].tolist(),
                               raw=-1,pick=-1,amount=0.,score=None)
        records.append(item)
    for tag in TIMES:
        ix=np.array([i for i,v in enumerate(records) if v['tag']==tag],int)
        if not len(ix):
            continue
        ds=old.snapshot([rows[i] for i in ix],x[ix],op[ix],tag)
        ok=eligible(ds['quotes'])
        est=income.apply(ds,models[tag])
        for ver in VERS:
            rule=risk.oldrule(tag) if ver=='15.1' else cfg['B']['rule'] if tag=='临场' else dict(risk.oldrule(tag),cap=1.)
            prior=[(v['batch'],str(v['lg'])) for v in existing if v['tag']==tag and v[ver]['pick']>=0]
            sel=risk.select(ds,est,rule,tag,prior)
            for j,i in enumerate(ix):
                v=records[i]
                v.update(price=ds['quotes'][j,0].tolist() if ok[j] else None,eligible=bool(ok[j]),
                         peers=int(valid(ds['quotes'][j:j+1,1:]).sum()),activity=bool(ds['activity'][j,0]))
                raw=int(sel['raw'][j])
                v[ver].update(raw=raw,pick=int(sel['pick'][j]),amount=float(sel['amount'][j]),
                              score=float(sel['score'][j,raw]) if raw>=0 else None)
        if tag=='临场':
            import movement152 as move
            import confirm152 as confirm
            confirm.check()
            adjusted,used,delta=move.update(subset(z,ix),ds,prob[ix],first[ix],move.rule())
            prior=[(v['batch'],str(v['lg'])) for v in existing if REVIEW in v and v[REVIEW]['pick']>=0]
            choice=confirm.select(ds,est,prior)
            for j,i in enumerate(ix):
                records[i][REVIEW]=dict(first=int(adjusted[j]),paired=bool(used[j]),delta=delta[j].tolist(),
                      raw=int(choice['raw'][j]),pick=int(choice['pick'][j]),amount=float(choice['amount'][j]))
    return records

def capture(start,stop,tag):
    fixtures,issues,excluded=predict.fixtures(start,stop,'',refresh=True)
    prevrows=readall()
    known={(v['sid'],v['tag']) for v in prevrows}
    todo=[r for r in fixtures if (r['sid'],tag) not in known]
    log=dict(start=str(start),end=str(stop),total=len(fixtures),requested=len(todo),excluded=dict(excluded),issues=issues,tag=tag)
    if not todo:
        return log
    print('采集',log,flush=True)
    hist,extra=predict.history_at(todo,rd(P/'model.json')['meta']['last_page'],predict.now())
    issues.extend(extra)
    near=[r for r in todo if 600<clock(r['at'])-datetime.now(ZONE).timestamp()<=1200]
    if near:
        money,extra=bot11.activity(near)
        issues.extend(extra)
        for r in near:
            if r['sid'] in money:
                r['money']=money[r['sid']]
    predict.fill_prices(todo,refresh=True)
    chosen=[]
    skipped=[]
    for r in todo:
        reason=''
        if r.get('price_late') or r['at']<=predict.now().strftime(predict.FMT):
            reason='已开赛或超时'
        elif not r.get('eu_fetched'):
            reason='未取到欧赔'
        elif not (clean:=prev.clean([r])):
            reason='有效初赔不足五家'
        else:
            slot=old.window(clean[0]) or '早期'
            if (r['sid'],slot) in known:
                reason='同场同窗已经记录'
            elif tag!='早期' and slot!=tag:
                reason='不在计价窗口'
            else:
                chosen.append(clean[0])
        if reason:
            skipped.append([r['sid'],r['at'],reason,r['notes']])
    log.update(skipped=skipped)
    if not chosen:
        return log
    rows=sorted(chosen,key=lambda r:(r['at'],r['sid']))
    x=bot12.matrix(hist,rows)
    decisions=infer(rows,x,prevrows)
    now=datetime.now(ZONE)
    if any(clock(r['at'])<=now.timestamp() for r in decisions):
        raise ValueError('预测生成超时，拒绝入账')
    key=now.strftime('%Y%m%d-%H%M%S-%f')
    path=J/('.'+key+'.tmp')
    path.mkdir(exist_ok=False,parents=True)
    save(path/'输入.json',rows)
    save(path/'决策.json',decisions)
    np.savez_compressed(path/'战绩.npz',x=x,sid=[r['sid'] for r in rows])
    log.update(qualified=len(rows),windows=dict(Counter(r['tag'] for r in decisions)),quotes=sum(r['eligible'] for r in decisions),
               picks=[sum(r[v]['pick']>=0 for r in decisions) for v in VERS],model=digest(R/'研究锁定.json'),
               source=digest(Path(__file__)),files={f.name:digest(f) for f in path.iterdir()})
    seal=datetime.now(ZONE)
    if any(REVIEW in r for r in decisions):
        log['review']={k:digest(R/k) for k in ['变价锁定.json','交叉复核锁定.json']}
        log['extra_picks']=sum(r[REVIEW]['pick']>=0 for r in decisions if REVIEW in r)
    if min(clock(r['at']) for r in decisions)<=seal.timestamp():
        raise ValueError('封存超过开球时间')
    log['sealed']=seal.isoformat()
    save(path/'封存.json',log)
    path.rename(J/key)
    return log

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('window')
    ap.add_argument('--tag',choices=('早期',*TIMES),default='早期')
    arg=ap.parse_args()
    T.mkdir(exist_ok=True,parents=True)
    predict.CACHE=T/'cache'
    with (T/'采集锁').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        result=capture(*predict.parse_query(arg.window),arg.tag)
        print({k:v for k,v in result.items() if k not in ['skipped','files']})
        save(T/('手动'+datetime.now(ZONE).strftime('%Y%m%d%H%M%S')+'.json'),result)
if __name__=='__main__':
    main()
