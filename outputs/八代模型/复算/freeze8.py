"""按时点分别封存分档首选、价格选择及资金方向。独立评分只读取封存后的数组。"""
from finance8 import *
import freeze7
def earlier7(d):
    old,opts,_=freeze7.restore()
    ix=d['group']!='八代新抽'
    np.testing.assert_array_equal(old['sid'],d['sid'][ix])
    p=np.zeros((len(ix),3));a=np.zeros(len(ix),int)
    p[ix],a[ix]=opts['main']
    x=cut6(d,~ix)
    six=x|dict(xi=np.zeros_like(x['xi']),cash=np.zeros_like(x['cash']),small=np.zeros(len(x['sid']),bool))
    q,b,_=apply6(six,json.loads((M6/'six.json').read_text()),get_lock()['selection'])
    keep=band(x)
    sub=cut6(x,keep);config=json.loads((G/'模型锁定.json').read_text())['config']
    values=predictions7(sub,json.loads((K7/'main.json').read_text()))
    q[keep]=probability(sub,values,config['scale'],config['weight'])
    b[keep]=choose7(sub,q[keep],values[-1],'main')
    p[~ix]=q;a[~ix]=b
    return p,a
def paths(close):
    files=[H/'复算'/(k+'.py') for k in ['bands8','ingest8','signals8','finance8','freeze8','validate8','last8','retrieve8']]
    files+=[P/'十月验证.json',P/'收益规则.json',H/'新抽锁定.json']
    files+=[A/n for n in ['新抽赛程.gz','新抽入选.gz','新增特征.npz','阵容分档.npz','无比分字段.gz','午前成交.gz','球员状态.gz','先前首发伤停.gz']]
    if close:files+=[A/'临场成交.gz',A/'临场报价.gz',H/'复算/quote8.py',H/'午间锁定.json']
    return files
def freeze8(close=False):
    tag='临场' if close else '午间'
    assert not (H/(tag+'锁定.json')).exists()
    x=load8()
    rows=list(read(A/'无比分字段.gz'))
    if close:x=with_late(x,rows)
    else:x.pop('retro')
    t,y=fit_rows(x);d=cut6(x,x['at']>=TEST)
    rows=[r for r in rows if r['at']>=TEST]
    np.testing.assert_array_equal(d['sid'],[r['sid'] for r in rows])
    v=json.loads((P/'十月验证.json').read_text())
    if not close:
        with np.load(Z/'训练阵容.npz') as z:
            for key in ('sid','prevxi','core'):np.testing.assert_array_equal(z[key],t[key])
    c=v['primary'];plan=json.loads((P/'收益规则.json').read_text())
    files=paths(close)
    if not close:
        out=dict(odds=(recouple(d['common']),d['prices'].argmin(1)),base=(d['baseprob'],d['base']),seven=earlier7(d))
    else:
        out={'noon':reopen(False)[1]['noon']}
    for kind in (['near','scenario'] if close else ['noon','bare','noxi','noflow']):
        model=train(t,y,kind)
        if kind in ('noon','noxi','noflow','bare'):assert set(model['params']).isdisjoint({'team','late','lateturn'})
        if kind=='near':assert 'team' not in model['params']
        path=P/(kind+'.json');save(path,model);files.append(path)
        p=predict8(d,model,c['scale'])
        out[kind]=(p,guarded(d,p,c))
        if kind=='noon':
            out['top']=(p,p.argmax(1))
            z=v['best'];q=predict8(d,model,z['scale'])
            out['wide']=(q,call8(d,q,z['cut'],z['gap'],z['edge']))
    book=prices8(rows,'near',{v['sid']:v for v in read(A/'临场报价.gz')}) if close else prices8(rows)
    tickets=strategies8(d,out,book,plan,close)
    vals={'sid':d['sid']}
    for k,(p,b) in out.items():
        assert (p>0).all() and np.allclose(p.sum(1),1) and np.isin(b,[0,1,2]).all()
        vals['p_'+k]=p;vals['b_'+k]=b
    for k,(b,odds,idx,ev,p) in tickets.items():
        vals['t_'+k]=b
        i=np.arange(len(b));ok=b>=0
        vals['o_'+k]=np.where(ok,odds[i,b],0.)
        vals['c_'+k]=np.where(ok,idx[i,b],-1)
        vals['v_'+k]=np.where(ok,ev[i,b],0.)
        vals['q_'+k]=np.where(ok,p[i,b],0.)
        vals['s_'+k]=np.where(ok,book['time'][i,idx[i,b]],'')
        vals['d_'+k]=np.where(ok,book['delay'][i,idx[i,b],b],0.)
        assert np.all(vals['o_'+k][ok]>1)
    path=A/(tag+'预测.npz')
    np.savez_compressed(path,**vals)
    files.append(path)
    save(H/(tag+'锁定.json'),dict(at=now6(),n=len(rows),new=int(sum(d['group']=='八代新抽')),fit=len(y),last_train=str(max(t['at'])),
        first=str(min(d['at'])),source=digest(G/'预测封存.json'),models=list(out),policies=list(tickets),
        files={str(k.relative_to(H)):digest(k) for k in files}))
    print(tag,'已封存',len(rows),{k:int(sum(v[0]>=0)) for k,v in tickets.items()},flush=True)
def reopen(close):
    tag='临场' if close else '午间'
    lock=json.loads((H/(tag+'锁定.json')).read_text())
    assert lock['source']==digest(G/'预测封存.json')
    for key,sha in lock['files'].items():assert digest(H/key)==sha,key
    with np.load(A/(tag+'预测.npz')) as f:z=dict(f)
    assert not {'hg','ag','y','target','score'}&set(z)
    return z,{k:(z['p_'+k],z['b_'+k]) for k in lock['models']},lock['policies']
if __name__=='__main__':
    with threadpool_limits(limits=1):freeze8(sys.argv[1]=='near')
