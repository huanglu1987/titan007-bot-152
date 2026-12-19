"""football-predictor-clean fe00897. Numeric weights only, no network or pickle."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

BOOKS = {"281":"Bet365","82":"立博","104":"Interwetten","177":"Pinnacle","115":"William Hill"}
CLASSES = ("主胜","客胜","平局")  # original LabelEncoder order
COLUMNS = ["五家PRO首选","双模型对照","历史Top5胜平负","历史Top5编号","历史Top5赛果","五家PRO主胜","五家PRO平局","五家PRO客胜","五家缺项","匹配库场数","匹配库来源"]


@lru_cache(maxsize=1)
def weights():
    import xgboost as xgb
    with np.load(Path(__file__).with_name("clean19.npz"),allow_pickle=False) as data:
        w = dict(data)
    booster = xgb.Booster()
    booster.load_model(bytearray(w.pop("xgb").tobytes()))
    booster.set_param({"nthread":1})
    return w, booster


def trees(w, key, x):
    # Concatenated sklearn trees with relative child indices.
    nodes, starts = w[key], w[key+"starts"]
    x = x.astype(np.float32)
    idx = np.broadcast_to(starts,(len(x),len(starts))).copy()
    while True:
        i,j = np.nonzero(nodes[idx,0] >= 0)
        if not len(i):
            break
        rows = nodes[idx[i,j]]
        right = x[i,rows[:,2].astype(int)] > rows[:,3]
        idx[i,j] = starts[j] + np.where(right, rows[:,1], rows[:,0]).astype(int)
    return nodes[idx,4:].mean(axis=1)


def infer(x, extra=()):
    from sklearn.svm import _libsvm
    w, booster = weights()
    history,pairs,ids_all,outcomes = (w[k] for k in ("history","pairs","ids","results"))
    if extra:
        history = np.vstack((history[:,:2],[r["gaps"] for r in extra]))
        pairs = np.concatenate((pairs,[r["pair"] for r in extra]))
        ids_all = np.concatenate((ids_all,[r["sid"] for r in extra]))
        outcomes = np.concatenate((outcomes,[r["result"] for r in extra]))
    def logistic(name, values):
        return softmax(values @ w[name].T + w[name+"b"],axis=1)
    pro = .3*trees(w,"rf",x) + .3*logistic("lr",x) + .4*booster.inplace_predict(x)
    spread = x.reshape(-1,5,3).std(axis=1,ddof=1).sum(axis=1)
    z = np.ascontiguousarray((np.column_stack((x,x.std(axis=1,ddof=1),spread))-w["mean"])/w["scale"])
    svm = _libsvm.predict_proba(z,w["support_"],w["support_vectors_"],w["_n_support"],
                                w["_dual_coef_"],w["_intercept_"],w["_probA"],w["_probB"],
                                svm_type=0,kernel="rbf",gamma=float(w["_gamma"]))
    ens = (trees(w,"erf",z)+svm+logistic("elr",z))/3
    top = np.sort(ens,axis=1)
    for prob, aux, gap in zip(pro,ens,(top[:,2]-top[:,1]).round(4),strict=True):
        pick = CLASSES[prob.argmax()]
        pair = pick+"-"+CLASSES[aux.argmax()]
        # Only compare observed dimensions in a rolling pool. Retain exact app.py
        # q_basic compatibility for original-library-only replays.
        query = [np.ptp(prob),gap] if extra else [np.ptp(prob),gap,0.,0.]
        dist = ((history-query)**2).sum(axis=1)
        dist += .1*(pairs != pair)
        ids = np.argsort(dist)[:5]
        results = outcomes[ids].tolist()
        yield dict(pair=pair,gaps=[float(np.ptp(prob)),float(gap)],pick=pick, probs=prob[[0,2,1]].tolist(), ids=ids_all[ids].tolist(),
                   results=results, counts="/".join(str(results.count(v)) for v in ("主胜","平局","客胜")))


def attach(rows):
    from predict import valid_euro, now
    batch, inputs = [], []
    for row in rows:
        if "clean5" in row:
            continue
        eu = valid_euro(row)
        missing = "、".join(name for k,name in BOOKS.items() if k not in eu)
        if missing or row["at"][:10] <= "2026-02-15":
            row["clean5"] = {"missing":missing or "早于历史库截止日"}
        else:
            batch.append(row)
            inputs.append([v for k in BOOKS for v in eu[k][:3]])
    if not batch:
        return
    try:
        clock = now().strftime("%Y-%m-%d %H:%M:%S")
        stop = min(r.get("forecast_at",clock) for r in batch)
        extra,source = pool(min(clock,stop),{r["sid"] for r in rows})
        predictions = list(infer(np.array(inputs,dtype=float),extra))
        for pred in predictions:
            pred["size"],pred["source"] = 2300+len(extra),source
    except Exception as exc:
        print("五家PRO计算失败，保留29.3",type(exc).__name__,file=sys.stderr)
        predictions = [{"missing":"推理异常"} for _ in batch]
    for row,d in zip(batch,predictions,strict=True):
        row["clean5"] = d


def columns(row):
    d = row["clean5"]
    if "missing" in d:
        return ["","未覆盖","","","","","","",d["missing"],"",""]
    return [d["pick"],"一致" if d["pick"]==row["pick"] else "分歧",d["counts"],
            "/".join(map(str,d["ids"])),"/".join(d["results"]),*[f"{p:.2%}" for p in d["probs"]],"",d["size"],d["source"]]


def summary(rows):
    flags = [columns(r)[1] for r in rows]
    return (f"29.3 与五家PRO首选一致 {flags.count('一致')} 场，分歧 {flags.count('分歧')} 场，"
            f"五家PRO未覆盖 {flags.count('未覆盖')} 场。历史Top5按主胜/平局/客胜计数，选择由你决定。")


@lru_cache(maxsize=1)
def ledger():
    import gzip, json, httpx
    from predict import CACHE, cache_put
    cache = CACHE/"clean5-settled.json"
    url = "https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/reports/clean5-history.json.gz"
    try:
        data = httpx.get(url,timeout=8).raise_for_status().content
        db = json.loads(gzip.decompress(data))
        rows = [r for r in db["games"].values() if "result" in r and "pair" in r]
        cache_put(cache,rows)
        return rows,"在线"
    except Exception as exc:
        print("历史增量获取失败",type(exc).__name__,file=sys.stderr)
        try:
            return json.loads(cache.read_text()),"缓存"
        except (OSError,ValueError):
            return [],"仅原库"


def pool(cutoff, exclude):
    if cutoff < "2026-12-19":
        return [],"仅原库"
    rows,status = ledger()
    return [r for r in rows if type(r["sid"]) is int and r["sid"] not in exclude and r["checked"][:19].replace("T"," ") < cutoff
            and r["at"] < cutoff and r["result"] in CLASSES],status


def table(rows):
    print("|北京时间|赛事|主队|客队|29.3首选|五家PRO首选|对照|历史胜/平/负|29.3次选|29代胜/平/负|五家PRO胜/平/负|风险提示|")
    print("|"+"---|"*12)
    import bot293
    for r in rows:
        b,flag,counts,_,_,h,d,a,missing,_,_ = columns(r)
        cells = [r["at"][5:],r["league"],r["home"],r["away"],r["pick"],b or missing,
                 flag,counts or "—",r["second"] or "—"," / ".join(r["text"]),
                 " / ".join([h,d,a]) if b else "—",bot293.risk_text(r) or "—"]
        print("|"+"|".join(v.replace("|","／") for v in cells)+"|")
