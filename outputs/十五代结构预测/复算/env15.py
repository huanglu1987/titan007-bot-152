"""十五代研究版共用路径与首选评估口径。"""
from pathlib import Path
import sys
from collections import Counter
G=Path(__file__).resolve().parents[1]
C=G.parents[1]/'work'/'v15'
sys.path.insert(0,str(G.parent/'十四代双模型'/'复算'))
import query14 as old
from shared14 import *
import returns14 as cash
from common13 import digest, stamp, cutoff

WEIGHT=G/'权重'
DEV=[f'2026-{i:02}-01' for i in range(5,11)]
def load_data():
    meta=rd(C/'来源.json')
    if digest(C/'赛前.npz')!=meta['inputs'] or digest(C/'赛果.npz')!=meta['outcomes']:
        raise ValueError('输入数据已变化')
    d=dict(np.load(C/'赛前.npz'))
    y=np.load(C/'赛果.npz')
    np.testing.assert_array_equal(y['sid'],d['sid'])
    return d,y['y']

def period(tag):
    src=rd(C/'来源.json')['sources14']
    for p in (tag+'.npz','结算.npz'):
        if digest(B/p)!=src[p]:
            raise ValueError('十四代数据已变化')
    d=load14(tag)
    label=dict(np.load(B/'结算.npz'))
    np.testing.assert_array_equal(d['sid'],label['sid'])
    return d,label

def writecsv(path,header,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([csv_safe(x) if isinstance(x,str) else x for x in r])
