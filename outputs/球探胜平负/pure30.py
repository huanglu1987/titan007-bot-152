"""Five normalized opening lines, thirty nearest completed matches, one vote per match."""
from datetime import datetime,timedelta
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
import clean5

LABELS=("主胜","平局","客胜")
GROUPS=("三方一致","两方一致","三方各异","未齐")
COLUMNS=["纯初赔首选","纯初赔次选","纯初赔30胜平负","纯初赔30编号","纯初赔库场数","纯初赔库来源","纯初赔缺项","三模型对照"]


def normalize(raw):
    inv=1/np.asarray(raw,dtype=float).reshape(-1,5,3)
    if not ((inv>0)&(inv<1)).all():
        raise ValueError("五家初赔不完整")
    return (inv/inv.sum(2,keepdims=True)).reshape(-1,15)


@lru_cache(maxsize=1)
def seed():
    with np.load(Path(__file__).with_name("patterns30.npz"),allow_pickle=False) as a:
        ids,at,results=a["ids"],a["at"],a["results"]
    with np.load(Path(__file__).with_name("pure30.npz"),allow_pickle=False) as a:
        x=a["x"]
    if x.shape!=(len(ids),15) or len(ids)!=9206:
        raise ValueError("纯初赔基础库不完整")
    return ids,at,x,results


def history(cutoff,exclude):
    ids,at,x,y=seed()
    limit=(datetime.fromisoformat(cutoff)-timedelta(hours=48)).strftime("%Y-%m-%d %H:%M")
    keep=(at<limit)&~np.isin(ids,list(exclude))
    ids,x,y=ids[keep],x[keep],y[keep]
    rows,source=clean5.pool(cutoff,exclude)
    extra=sorted((r for r in rows if "x15" in r),key=lambda r:(r["at"],r["sid"]))
    if len(extra)!=len(rows):
        source+=f"（缺少{len(rows)-len(extra)}场增量特征）"
    if extra:
        ids=np.r_[ids,[r["sid"] for r in extra]]
        x=np.vstack((x,[r["x15"] for r in extra]))
        y=np.r_[y,[r["result"] for r in extra]]
    if (len(set(ids))!=len(ids) or len(ids)<30 or not ((x>0)&(x<1)).all()
            or not np.allclose(x.reshape(-1,5,3).sum(2),1)):
        raise ValueError("纯初赔库异常或不足30场")
    return (ids,x,y),source


def decide(counts):
    a,b,_=sorted(range(3),key=lambda j:-counts[j])
    second=LABELS[b] if (counts[a]-counts[b])/30<=.12 and counts[b]>=9 else ""
    return LABELS[a],second


def match(pool,queries):
    ids,x,y=pool
    for start in range(0,len(queries),64):
        dist=cdist(queries[start:start+64],x)
        for j in np.argsort(dist,axis=1,kind="stable")[:,:30]:
            results=y[j].tolist()
            counts=[results.count(v) for v in LABELS]
            pick,second=decide(counts)
            yield dict(pick=pick,second=second,counts="/".join(map(str,counts)),ids=ids[j].tolist(),size=len(ids))


def attach(rows):
    from predict import valid_euro,now
    batch,raw=[],[]
    for r in rows:
        if "pure30" in r:
            continue
        eu=valid_euro(r)
        missing="、".join(name for k,name in clean5.BOOKS.items() if k not in eu)
        if missing:
            r["pure30"]={"missing":missing}
            continue
        batch.append(r)
        raw.append([eu[k][:3] for k in clean5.BOOKS])
    if not batch:
        return
    try:
        clock=now().strftime("%Y-%m-%d %H:%M:%S")
        cutoff=min([clock]+[r.get("forecast_at",clock) for r in batch])
        pool,source=history(cutoff,{int(r["sid"]) for r in rows})
        pred=[dict(v,source=source) for v in match(pool,normalize(raw))]
    except Exception as e:
        print("纯初赔匹配失败，前两模型照常显示",type(e).__name__,file=sys.stderr)
        pred=[{"missing":"推理异常"} for _ in batch]
    for r,d in zip(batch,pred,strict=True):
        r["pure30"]=d


def group(r):
    a,b,c=r["pick"],r["top30"].get("pick"),r.get("pure30",{}).get("pick")
    return GROUPS[len({a,b,c})-1] if a and b and c else GROUPS[-1]


def columns(r):
    d=r["pure30"]
    return [d.get("pick",""),d.get("second",""),d.get("counts",""),"/".join(map(str,d.get("ids",[]))),
            d.get("size",""),d.get("source",""),d.get("missing",""),group(r)]


def summary(rows):
    groups=[group(r) for r in rows]
    return "★ "+"，".join(f"{v} {groups.count(v)} 场" for v in GROUPS)+f"。纯初赔动态双选 {sum(bool(r['pure30'].get('second')) for r in rows)} 场。"
