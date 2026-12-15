"""看到原组和额外存档后提出的补充假设。仅追加组是该假设的留出检验。"""
from protocol import *
def mix(d,options):
    q,a=options['base']
    p,b=options['dual']
    keep=(d['count']>=3)&((a==1)|(b==1))
    return np.where(keep[:,None],q,p),np.where(keep,a,b)
def register():
    assert not (ROOT/'追加预测锁定.json').exists()
    assert not (DATA/'追加入选.gz').exists()
    record=dict(time=now(),model=digest(ROOT/'模型锁定.json'),code=digest(Path(__file__)),sample=digest(DATA/'追加抽样.gz'),
        choice='亚盘至少3家且任一方案首选平局时沿用3.1的概率与首选，其他按五代多信号方案。没有符合要求的变赔明细时仍回退3.1。所有欧洲初盘至少5家的比赛都计分。',
        purpose='探索性补充，不能变更既有主方案。原组和存档参与了提出假设，只有追加组可用来检验这条新规则。')
    save(ROOT/'补充假设锁定.json',record)
    print(record['time'])
def add(d,out):
    conf=json.loads((ROOT/'补充假设锁定.json').read_text())
    assert conf['code']==digest(Path(__file__)) and conf['sample']==digest(DATA/'追加抽样.gz') and conf['model']==digest(ROOT/'模型锁定.json')
    return out|{'guard':mix(d,out)}
def archive_guard(group):
    d,out=check_group(group)
    p,f=add(d,out)['guard']
    np.savez_compressed(DATA/(group+'补充预测.npz'),sid=d['sid'],p=p,f=f)
    save(ROOT/(group+'补充预测锁定.json'),dict(time=now(),sha=digest(DATA/(group+'补充预测.npz')),hypothesis=digest(ROOT/'补充假设锁定.json')))
def extend(group):
    d,out=check_group(group)
    lock=json.loads((ROOT/(group+'补充预测锁定.json')).read_text())
    assert digest(DATA/(group+'补充预测.npz'))==lock['sha'] and lock['hypothesis']==digest(ROOT/'补充假设锁定.json')
    result=add(d,out)
    with np.load(DATA/(group+'补充预测.npz')) as z:
        np.testing.assert_array_equal(z['sid'],d['sid'])
        np.testing.assert_array_equal(z['p'],result['guard'][0])
        np.testing.assert_array_equal(z['f'],result['guard'][1])
    return d,result
if __name__=='__main__':
    for group in sys.argv[1:]:
        if group=='lock':register()
        else:archive_guard(group)
