"""在读取扩展组赛果之前锁定每场全部选择与参考报价。"""
from model10 import *
from fetch10 import roster
def inputs10():
    rows=list(read(D10/'扩展报价.gz'));files=roster();cash=list(read(D10/'扩展成交.gz'))
    assert len(rows)==len(files)==len(cash)==len(set(r['sid'] for r in rows))
    for v,r,m in zip(rows,files,cash):
        assert all(v[k]==r[k] for k in ['sid','at','home','away','lg'])
        assert all(m[k]==r[k] for k in ['sid','eid','slug'])
    good=[j for j,v in enumerate(rows) if len(v.get('eu',{}))>=5]
    missing=Counter('开赛时间不符' if '时间不符' in v['issue'] else v['issue'] for v in rows if 'issue' in v)
    audit=dict(total=len(rows),n=len(good),below=sum('eu' in v and len(v['eu'])<5 for v in rows),problems=dict(missing))
    assert audit['n']+audit['below']+sum(missing.values())==len(rows)
    return [rows[j] for j in good],[cash[j] for j in good],audit
def prepare10(rows,cash):
    x=opening9(rows)|quote_matrix(rows)
    assert all(r['at']<=v['at'] for r,v in zip(rows,rows[1:]))
    x['tech'],x['tt']=lagged(rows,list(read(I/'技术历史.gz')),tech,recent_tech,195)
    assert np.all(x['tt']<=np.asarray([hour(v['at'])-32 for v in rows])[:,None])
    x['fund']=np.asarray([flow(r,m) if ok else np.zeros(17) for r,m,ok in zip(rows,cash,x['eligible'])])
    old={v['sid'] for v in read(A/'无比分字段.gz')}
    x['in_archive']=np.array([v['sid'] in old for v in rows])
    assert all(k not in x for k in ['actual','former','y','result','health'])
    return x
def frozen_outputs(d,models):
    s=infer10(d);alloc=allocate(d,s,models)
    return s|alloc
def testdata(d,models,ref):
    z,w=no_line(d);no_leak(z,w)
    # 即使名单或5分钟后的价格被全部更改，本时点的选择和金额也应一致。
    for tag in ('health','actual','former'):z[tag][:]=1.234
    z['delay']=np.full_like(d['delay'],7.)
    x=frozen_outputs(z,models)
    for k in ref:
        if k!='delay':np.testing.assert_array_equal(ref[k],x[k])
    q=d['book'].copy();q[:,ORDER.index(KEY9)]=[1.48,4.2,5.5]
    tmp=frozen_outputs(d|dict(book=q),models)
    for k in ('prob','market','calprob'):np.testing.assert_allclose(tmp[k],ref[k],atol=1e-12,rtol=0)
    for kind in ['risk','sizing']:
        j=list(KEYS10).index(kind)
        _,daily_total=daily(d['days'],[ref['stakes'][:,j]])
        assert np.max(daily_total)<=AMOUNT+1e-7
def freeze():
    lock=K/'扩展决策锁定.json'
    assert not lock.exists()
    m=locked10();rows,cash,a=inputs10()
    d=prepare10(rows,cash)
    s=frozen_outputs(d,m)
    testdata(d,m,s)
    np.savez_compressed(D10/'扩展输入.npz',**d)
    np.savez_compressed(D10/'扩展决策.npz',**s,sid=d['sid'])
    links=[D10/f for f in ['扩展成交.gz','扩展报价.gz','扩展输入.npz','扩展决策.npz']]+[K/'方案与权重锁定.json',K/'复算/freeze10.py',K/'复算/score10.py']
    a.update(when=now6(),files={str(p.relative_to(K)):digest(p) for p in links},tickets={k:int((s['stakes'][:,j]>0).sum()) for j,k in enumerate(KEYS10)})
    commit10(lock,a);print('扩展样本决策已锁定',a['when'],a['n'],a['tickets'])
def unseal10():
    a=rd(K/'扩展决策锁定.json')
    for p,h in a['files'].items():assert digest(K/p)==h,p
    with np.load(D10/'扩展输入.npz') as f:d=dict(f)
    models=locked10();ref=frozen_outputs(d,models)
    with np.load(D10/'扩展决策.npz') as f:
        np.testing.assert_array_equal(d['sid'],f['sid'])
        for k,v in ref.items():np.testing.assert_array_equal(v,f[k])
    return a,d,ref
if __name__=='__main__':freeze()
