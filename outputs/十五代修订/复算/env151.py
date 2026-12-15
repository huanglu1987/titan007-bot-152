"""15.1 候选只读依赖。封存和查询均与原程序分开。"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
TEMP=ROOT.parents[1]/'work'/'v151'
sys.path.insert(0,str(ROOT.parent/'十五代结构预测'/'复算'))
from env15 import *
import query15 as prev
import result15 as base
import profit15 as income
import score15 as scoring
import score14
from train15 import splits

def joined():
    d,y=load_data()
    m=np.load(W/'matrix.npz')
    index={k:i for i,k in enumerate(m['sid'])}
    ix=[index[s] for s in d['sid']]
    np.testing.assert_array_equal(m['at'][ix],d['at'])
    x=m['x'][ix,:59].copy()
    assert np.isfinite(x).all()
    return d,y,x

def vector(a,j):
    return a[np.arange(len(j)),j]

def load151():
    prev.load_models()
    lock=rd(ROOT/'封存.json')
    for key,h in lock['source'].items():
        if digest(ROOT/'复算'/key)!=h:
            raise ValueError('代码核对失败 '+key)
    if digest(G/'锁定.json')!=lock['base'] or digest(ROOT/'参数.json')!=lock['config']:
        raise ValueError('十五代或修订权重校验失败')
    return rd(ROOT/'参数.json')
