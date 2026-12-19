"""football-predictor-clean fe00897. Numeric weights only, no network or pickle."""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax

BOOKS = {"281":"Bet365","82":"立博","104":"Interwetten","177":"Pinnacle","115":"William Hill"}
CLASSES = ("主胜","客胜","平局")  # original LabelEncoder order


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


def features(x):
    from sklearn.svm import _libsvm
    w, booster = weights()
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
        yield dict(pair=pair, gaps=[float(np.ptp(prob)),float(gap)],
                   probs=prob[[0,2,1]].tolist(), ensemble=aux[[0,2,1]].round(4).tolist(), pick=pick)


def infer(x, extra=()):
    """Original five-neighbour replay for old reports only."""
    w, _ = weights()
    history,pairs,ids_all,outcomes = (w[k] for k in ("history","pairs","ids","results"))
    if extra:
        history = np.vstack((history[:,:2],[r["gaps"] for r in extra]))
        pairs = np.concatenate((pairs,[r["pair"] for r in extra]))
        ids_all = np.concatenate((ids_all,[r["sid"] for r in extra]))
        outcomes = np.concatenate((outcomes,[r["result"] for r in extra]))
    for features_row in features(x):
        pair=features_row["pair"]
        query=features_row["gaps"] + ([] if extra else [0.,0.])
        dist = ((history-query)**2).sum(axis=1)
        dist += .1*(pairs != pair)
        ids = np.argsort(dist)[:5]
        results = outcomes[ids].tolist()
        yield dict(**features_row, ids=ids_all[ids].tolist(),results=results,
                   counts="/".join(str(results.count(v)) for v in ("主胜","平局","客胜")))


@lru_cache(maxsize=1)
def ledger():
    import gzip, json, httpx
    from predict import CACHE, cache_put
    cache = CACHE/"clean5-settled.json"
    url = "https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/refs/heads/reports/clean5-history.json.gz"
    try:
        data = httpx.get(url,timeout=8).raise_for_status().content
        db = json.loads(gzip.decompress(data))
        rows = [r for r in db["games"].values() if "result" in r and "pair" in r]
        if any("x15" not in r for r in rows):
            raise ValueError("旧版历史缺少纯初赔特征")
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
