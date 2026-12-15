"""首选、风险排序和对照组一次生成，独立评分前封存。"""
from target7 import *
from evaluate6 import check_prediction
NAMES7={'odds':'只按最低初赔','base':'3.1 重建','five':'五代补充','six':'六代主方案','main':'七代专项主方案',
        'top':'专项只取概率最高项','bold':'专项扩大改判','wide':'全范围扩大改判','tail':'专项两类高风险均改判','old':'专项沿用旧覆盖',
        'noflow':'专项去掉成交','noxi':'专项去掉阵容伤停','noextra':'专项去掉新资料和历史角色'}
MODES=('main','old','noflow','noxi','noextra')
def original(d):
    # 复原六代数据可见范围。检查旧测试逐项重放一致性。
    a=load6()
    z=d.copy()
    j=d['group']!='新抽'
    np.testing.assert_array_equal(a['sid'],d['sid'][j])
    for k in ['xi','cash']:
        z[k]=d[k].copy();z[k][j]=a[k]
    z['small']=np.zeros(len(j),bool)
    z['cash'][~j]=0.
    records=list(read(B/'新抽入选.gz'))
    np.testing.assert_array_equal(d['sid'][~j],[r['sid'] for r in records])
    z['xi'][np.flatnonzero(~j)[[r['lg'] not in MAJOR|SECOND for r in records]]]=0.
    return z
def transform(d,orig,variant):
    if variant=='old':return orig
    erase={'main':[],'noflow':['cash','small'],'noxi':['xi','fpl'],'noextra':['xi','fpl','cash','small','att','role']}[variant]
    return d|{k:np.zeros_like(d[k]) for k in erase}
def files7():
    return [B/n for n in ['新抽赛程.gz','新抽入选.gz','新抽基础.npz','联合基础.npz','阵容与资金.npz','赛前字段.gz','扩展成交.gz','先前首发伤停.gz',
                          '资金赛程.gz','市场球队映射.json']]+[G/'复算'/f'{k}.py' for k in ['prep7','flow7','inputs7','target7','freeze7','score7']]+[G/'新抽锁定.json']
def train_all(d,orig):
    train,y=fit_rows(d)
    config=fit_choice(train,y)
    print('十月选型',config['fit'],config['validate'],config['best'],flush=True)
    models={}
    for key in MODES:
        t,b=fit_rows(transform(d,orig,key))
        j=band(t)
        models[key]=train7(cut6(t,j),b[j])
    return config,models
def options7(d,orig,models,config):
    sel=d['at']>=TEST
    test=cut6(d,sel);old=cut6(orig,sel)
    keep=band(test)
    model6=json.loads((M6/'six.json').read_text())
    p,a,_=apply6(old,model6,get_lock()['selection'])
    oldsel=test['group']!='新抽'
    with np.load(L/'检验预测.npz') as before:
        np.testing.assert_array_equal(test['sid'][oldsel],before['sid'])
        np.testing.assert_array_equal(a[oldsel],before['six_pick'])
        np.testing.assert_allclose(p[oldsel],before['six'],rtol=1.e-10,atol=1.e-12)
    out=dict(odds=(recouple(test['common']),test['prices'].argmin(1)),base=(test['baseprob'],test['base']),
            five=(test['prob'],test['five']),six=(p,a))
    best=config['best']; meta=None
    for key in MODES:
        tr=cut6(transform(test,old,key),keep)
        z=predictions7(tr,models[key])
        value=probability(tr,z,best['scale'],best['weight'])
        for item in (['main','top','bold'] if key=='main' else [key]):
            pred=a.copy();pr=p.copy()
            pr[keep]=value
            pred[keep]=choose7(tr,value,z[-1],item if key=='main' else 'main')
            out[item]=(pr,pred)
            assert np.array_equal(pred[~keep],a[~keep])
        if key=='main':
            meta=z[-1]
            j,f,u,_=view(tr)
            trigger_loss=value[j,u]/config['tail'][0];trigger_draw=value[:,1]/config['tail'][1]
            alt=a.copy()
            alt[keep]=np.where(np.maximum(trigger_loss,trigger_draw)>=1.,np.where(trigger_loss>trigger_draw,u,1),out['main'][1][keep])
            out['tail']=(out['main'][0],alt)
    # 单列对照：专项使用扩大判定，其他场次用上一轮已封存的扩大判冷规则。
    valid_inputs=raw(test,model6)
    q=probs(test,valid_inputs,get_lock()['selection']['scale'],get_lock()['selection']['weight'])
    b=choose6(test,valid_inputs,q,'拓展')
    b[keep]=out['bold'][1][keep];q[keep]=out['bold'][0][keep];out['wide']=(q,b)
    assert set(out)==set(NAMES7)
    return test,out,meta
def freeze():
    assert not (G/'预测封存.json').exists() and not (G/'检验结果.json').exists()
    d=load7();orig=original(d)
    config,models=train_all(d,orig)
    for k,m in models.items():save(K7/(k+'.json'),m)
    save(K7/'参数选择.json',config)
    files=files7()+list(K7.glob('*.json'))
    plan=dict(time=now6(),samples=G.name,validation=VAL,limit=LIMIT,test=TEST,threshold='1.50<=最低平均初赔<1.80，保留10位小数再分档',
       primary='六代全样本和新抽合计全部合格场次。新抽单列并检验可重复性。六代历史成绩在上一轮已经可见。',
       rule='仅用该档样本学习低赔方输球、打平、不胜及不胜时输球四项。主方案专项外沿用六代，专项内在概率接近时要求至少两项来源支持，其他按最高概率。',
       warnings='每天专项内按输球概率、打平概率分别取最高15%，四舍五入，同分按比赛编号。预警不能增加首选得分。按日配对重采样20000次。',
       names=NAMES7,config=config['best'],tail=config['tail'],source6=digest(S/'模型锁定.json'),files={str(k.relative_to(G)):digest(k) for k in files})
    save(G/'模型锁定.json',plan)
    d,out,meta=options7(d,orig,models,config)
    dup={'sid':d['sid'],'flag':band(d),'signals':meta}
    for k,(p,a) in out.items():
        assert (p>0).all() and np.isfinite(p).all() and np.allclose(p.sum(1),1.) and np.isin(a,[0,1,2]).all()
        dup[k]=p;dup[k+'_pick']=a
    np.savez_compressed(B/'检验预测.npz',**dup)
    x=dict(at=now6(),n=len(d['sid']),band=int(band(d).sum()),new=int((d['group']=='新抽').sum()),
           decision=digest(G/'模型锁定.json'),pred=digest(B/'检验预测.npz'))
    save(G/'预测封存.json',x)
    print(x,flush=True)
def restore():
    a=json.loads((G/'预测封存.json').read_text());b=json.loads((G/'模型锁定.json').read_text())
    assert a['decision']==digest(G/'模型锁定.json') and a['pred']==digest(B/'检验预测.npz')
    assert b['source6']==digest(S/'模型锁定.json') and all(digest(G/k)==v for k,v in b['files'].items())
    d=load7();d=cut6(d,d['at']>=TEST)
    with np.load(B/'检验预测.npz') as z:
        assert np.array_equal(z['sid'],d['sid']) and np.array_equal(z['flag'],band(d)) and 'y' not in z
        return d,{k:(z[k],z[k+'_pick']) for k in NAMES7},z['signals']
if __name__=='__main__':
    with threadpool_limits(limits=1):freeze()
