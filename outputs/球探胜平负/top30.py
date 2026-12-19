"""Independent second pick. See football-predictor-clean b781cd1, rolling correction."""
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.distance import cdist
import clean5
import pure30

LABELS = ("主胜","平局","客胜")
COLUMNS = ["双重匹配Top30首选","双模型对照","历史Top5胜平负","历史Top5编号","历史Top5赛果",
           "Top30强参考数","Top30强参考胜平负","模式Top30编号","五家缺项","匹配库场数","匹配库来源","六项差值模式",
           "Top30次选","Top30全部胜平负","Top30综合得分","Top30方向关系","Top30前两名相对分差"]


def pattern(gaps):
    v = np.floor(gaps*100+1e-8).astype("i4")
    windows = np.lib.stride_tricks.sliding_window_view(v,3,axis=1)
    x = np.diff(np.sort(windows,axis=-1),axis=-1).transpose(0,2,1,3).reshape(len(v),6,2)
    swap = x[:,:,1]==0
    x[swap] = x[swap][:,::-1]
    return x


def votes(y,indices,strong=None):
    weight = np.broadcast_to(1/np.arange(1,indices.shape[1]+1),indices.shape)
    if strong is not None:
        weight = weight*strong
    scores = (np.eye(3)[y[indices]]*weight[:,:,None]).sum(axis=1)
    peak = scores.max(1,keepdims=True)
    return scores/np.where(peak>0,peak,1)


@lru_cache(maxsize=1)
def seed():
    w,_ = clean5.weights()
    with np.load(Path(__file__).with_name("patterns30.npz"),allow_pickle=False) as data:
        a = dict(data)
    if len(a["ids"])!=9206 or len(a["original"])!=len(w["ids"]):
        raise ValueError("Top30 history incomplete")
    return a, (w["ids"],w["history"][:,:2],w["pairs"],a["original"],w["results"])


def base(cutoff):
    a,old = seed()
    limit = (datetime.fromisoformat(cutoff)-timedelta(hours=48)).strftime("%Y-%m-%d %H:%M")
    n = a["at"].searchsorted(limit)
    return tuple(np.concatenate((v,a[k][:n])) for k,v in zip(("ids","gaps","pairs","patterns","results"),old))


def ranked(d,k):
    # Explicit generic quicksort avoids AVX-specific equal-key ordering on Linux.
    return d.astype(np.longdouble).argsort(axis=1,kind="quicksort")[:,:k]


def neighbours(features,history):
    _,gaps,pairs,_,_ = history
    dist = cdist([d["gaps"] for d in features],gaps,"sqeuclidean")
    dist += .1*(np.array([d["pair"] for d in features])[:,None]!=pairs)
    idx = ranked(dist,5)
    return idx,pattern(gaps[idx])


def extend(pool,rows):
    if not rows:
        return pool
    return tuple(np.concatenate((v,np.array([r[key] for r in rows],dtype=v.dtype)))
                 for v,key in zip(pool,("sid","gaps","pair","pattern","result")))


def history(cutoff,exclude):
    static = base(cutoff)
    extra,source = clean5.pool(cutoff,exclude)
    # Old reports predate the second-stage pattern column. Reconstruct those
    # features using only information available before that report's noon.
    extra = sorted((dict(g) for g in extra),key=lambda r:(r["at"],r["sid"]))
    for day in sorted({g["day"] for g in extra if "pattern" not in g}):
        stop = day+" 12:00:00"
        prior = [g for g in extra if g["checked"][:19].replace("T"," ")<stop and g["day"]<day]
        batch = [g for g in extra if g["day"]==day and "pattern" not in g]
        _,p = neighbours(batch,extend(base(stop),prior))
        for g,v in zip(batch,p,strict=True):
            g["pattern"] = v.tolist()
    result = extend(static,extra)
    if len(set(result[0]))!=len(result[0]) or not exclude.isdisjoint(result[0][len(seed()[1][0]):]):
        raise ValueError("Top30 duplicate match")
    return result,source


def counts(values):
    return "/".join(str(values.count(label)) for label in LABELS)


def dynamic(scores, counts):
    # Fixed on October 15-31. Margins are relative to all three scores.
    first, runner, _ = sorted(range(3),key=lambda j:-scores[j])
    gap = (scores[first]-scores[runner])/sum(scores)
    n = sum(counts)
    enabled = gap<=.16 and n>=10 and 3*counts[runner]>=n
    return LABELS[runner] if enabled else "",gap


def values(d):
    return "/".join(f"{v:.4f}" for v in d["scores"])


def relation(r):
    if flag(r)=="分歧":
        return "交叉一致" if r["top30"].get("backup")==r["pick"] else "完全分歧"
    return flag(r)


def score(features,pool):
    ids,gaps,pairs,patterns,results = pool
    y = np.array([LABELS.index(v) for v in results])
    for start in range(0,len(features),64):
        batch = features[start:start+64]
        near,p = neighbours(batch,pool)
        hits = np.zeros((len(batch),len(ids)),dtype="i1")
        for j in range(6):
            code = patterns[:,j,0].astype("i4")*10000 + patterns[:,j,1]
            hits += (p[:,j,0,None]*10000+p[:,j,1,None])==code
        diff = cdist(p.reshape(len(batch),12),patterns.reshape(len(ids),12),"cityblock")/6
        rank = ranked((6.-hits)*1000+diff,30)
        strong = np.take_along_axis(hits,rank,axis=1)>=4
        model = .4*np.array([d["probs"] for d in batch])+.6*np.array([d["ensemble"] for d in batch])
        first,second = .3*votes(y,near),.2*votes(y,rank,strong)
        total = .5*model+first+second
        if not np.isfinite(total).all():
            raise ValueError("Top30 invalid score")
        for i,k in enumerate(total.argmax(1)):
            basic = results[near[i]].tolist()
            used = results[rank[i,strong[i]]].tolist()
            backup,gap = dynamic(total[i].tolist(),[used.count(a) for a in LABELS])
            yield dict(backup=backup,gap=gap,scores=total[i].tolist(),hist=(first[i]+second[i]).tolist(),
                       all_counts=counts(results[rank[i]].tolist()),pick=LABELS[k],counts=counts(basic),ids=ids[near[i]].tolist(),
                       results=basic,pattern=p[i].tolist(),rank=ids[rank[i]].tolist(),
                       strong=len(used),strong_counts=counts(used),size=len(ids))


def attach(rows):
    from predict import valid_euro, now
    batch,inputs = [],[]
    for r in rows:
        if "top30" in r:
            continue
        eu = valid_euro(r)
        missing = "、".join(name for k,name in clean5.BOOKS.items() if k not in eu)
        if missing or r["at"][:10]<="2026-02-15":
            r["top30"] = {"missing":missing or "早于原库截止日"}
            continue
        batch.append(r)
        inputs.append([v for k in clean5.BOOKS for v in eu[k][:3]])
    if not batch:
        return
    try:
        clock = now().strftime("%Y-%m-%d %H:%M:%S")
        cutoff = min([clock]+[r.get("forecast_at",clock) for r in batch])
        pool,source = history(cutoff,{r["sid"] for r in rows})
        pred = list(score(list(clean5.features(np.array(inputs,float))),pool))
        for item in pred:
            item["source"] = source
    except Exception as exc:
        print("双重匹配Top30计算失败，保留29.3",type(exc).__name__,file=sys.stderr)
        pred = [{"missing":"推理异常"} for _ in batch]
    for r,d in zip(batch,pred,strict=True):
        r["top30"] = d


def flag(r):
    b = r["top30"].get("pick")
    return "未覆盖" if not b else "一致" if b==r["pick"] else "分歧"


def columns(r):
    d = r["top30"]
    if "missing" in d:
        return ["","未覆盖","","","","","","",d["missing"],"","",""]+[""]*5
    return [d["pick"],flag(r),d["counts"],"/".join(map(str,d["ids"])),"/".join(d["results"]),
            d["strong"],d["strong_counts"],"/".join(map(str,d["rank"])),"",d["size"],d["source"],
            "/".join(f"{a}-{b}" for a,b in d["pattern"]),d["backup"],d["all_counts"],values(d),relation(r),f'{d["gap"]:.4%}']


def priority(rows):
    if rows and "pure30" in rows[0]:
        return sorted(rows,key=lambda r:(pure30.GROUPS.index(pure30.group(r)),r["at"],r["sid"]))
    return sorted(rows,key=lambda r:(flag(r)!="一致",r["at"],r["sid"]))


def summary(rows):
    flags = [flag(r) for r in rows]
    return (f"29.3 与双重匹配 Top30 首选一致 {flags.count('一致')} 场，分歧 {flags.count('分歧')} 场，"
            f"其中交叉一致 {sum(relation(r)=='交叉一致' for r in rows)} 场。Top30 动态双选 {sum(bool(r['top30'].get('backup')) for r in rows)} 场。"
            f"Top30 未覆盖 {flags.count('未覆盖')} 场。优先展示三方一致场次，三个首选独立保留。")


def table(rows,limit=None):
    import bot293
    print("|北京时间|赛事|主队|客队|三模型对照|29.3首选|双重匹配Top30|纯初赔首选|纯初赔次选|纯初赔30胜/平/负|前两模型|Top30次选|综合得分胜/平/负|基础5胜/平/负|全部30胜/平/负|强参考胜/平/负|29.3次选|29代胜/平/负|风险提示|")
    print("|"+"---|"*19)
    for r in priority(rows)[:limit]:
        d = r["top30"]
        u=r["pure30"]
        group=pure30.group(r)
        cells = [r["at"][5:],r["league"],r["home"],r["away"],"★ 三方一致" if group=="三方一致" else group,
                 r["pick"],d.get("pick","未覆盖"),u.get("pick","未覆盖"),u.get("second") or "—",u.get("counts","—"),
                 "一致" if flag(r)=="一致" else d.get("missing",relation(r)),d.get("backup") or "—",
                 values(d) if "scores" in d else "—",d.get("counts","—"),d.get("all_counts","—"),
                 d.get("strong_counts","—"),r["second"] or "—"," / ".join(r["text"]),bot293.risk_text(r) or "—"]
        print("|"+"|".join(v.replace("|","／") for v in cells)+"|")
