"""Incrementally index immutable daily reports. No private files or Gemini data."""
import base64
import gzip
import json
import sys, re
from datetime import timedelta
import archive
import t15 as t
import clean5
import pure30

FILE = "clean5-history.json.gz"


def add_vectors(db, rows):
    for key,r in rows.items():
        g=db["games"][str(key)]
        if "pair" not in g or "x15" in g:
            continue
        if any(g[k]!=r[k] for k in ("sid","day","at","lg","home","away")):
            raise ValueError("五家初赔记录与午报不一致")
        g["x15"]=pure30.normalize([r["opening"][k] for k in clean5.BOOKS])[0].tolist()


def register(db, day, rows):
    fresh = [r for sid,r in rows.items() if sid not in db["games"]]
    ready = []
    for r in fresh:
        g = {k:r[k] for k in ("sid","lg","league","home","away","day","at","pick")}
        g["missing"] = [k for k in clean5.BOOKS if k not in r["opening"]]
        db["games"][str(r["sid"])] = g
        if "pattern" in r:
            g["pattern"] = r["pattern"]
        if not g["missing"]:
            ready.append((g,[v for k in clean5.BOOKS for v in r["opening"][k]]))
    if ready:
        import numpy as np
        for (g,_),pred in zip(ready,clean5.features(np.array([x for _,x in ready],float)),strict=True):
            g.update(pair=pred["pair"],gaps=pred["gaps"])
    add_vectors(db,{str(r["sid"]):r for r in fresh})
    db["days"][day] = len(rows)


def settle(db, now, fetch):
    pending = {}
    for g in db["games"].values():
        at = t.bj(g["at"])
        if "result" in g or now < at+timedelta(hours=2):
            continue
        day = (at-timedelta(hours=10)).date()
        if day < now.date() and ((now.date()-day).days <= 10 or now.weekday()==0):
            pending.setdefault(day,[]).append(g)
    failures = []
    for day, games in pending.items():
        try:
            finals = fetch(day,True)
        except (ValueError,OSError,RuntimeError):
            failures.append(str(day))
            continue
        for g in games:
            matches = [s for s in finals if t.identity(g,s) and str(s["lg"])==g["lg"]]
            if len(matches)!=1:
                continue
            s = matches[0]
            h,a = s["hg"],s["ag"]
            g.update(result="主胜" if h>a else "客胜" if h<a else "平局",
                     score=[h,a],checked=now.isoformat())
    return failures


def main():
    head,base,_ = archive.state("2026-12-18")
    files = archive.tree(base)
    old = files.get(FILE)
    def read(sha):
        return base64.b64decode(archive.api("/git/blobs/"+sha)["content"])
    raw = read(old) if old else None
    db = json.loads(gzip.decompress(raw)) if old else {"days":{},"games":{}}
    for d in sorted(files):
        if not re.fullmatch(r"20[0-9]{2}-[0-9]{2}-[0-9]{2}",d) or d<"2026-12-18" or d in db["days"]:
            continue
        folder = archive.tree(files[d])
        if not archive.present(folder):
            raise ValueError("午报未完整归档 "+d)
        n = json.loads(read(folder["status.json"]))["matches"]
        rows = t.schedule(d,include_pattern=True) if n else {}
        if len(rows)!=n:
            raise ValueError("午报有效场数不一致 "+d)
        register(db,d,rows)
    for day in sorted({r["day"] for r in db["games"].values() if "pair" in r and "x15" not in r}):
        add_vectors(db,t.schedule(day))
    if any("pair" in g and "x15" not in g for g in db["games"].values()):
        raise ValueError("纯初赔历史不完整")
    failures = settle(db,t.now(),t.titan.calendar)
    games = list(db["games"].values())
    print("登记",len(games),"已结算",sum('result' in r for r in games),
          "可匹配",sum('result' in r and 'pair' in r for r in games),"待查页",failures)
    data = gzip.compress(json.dumps(db,ensure_ascii=False,separators=(',',':')).encode(),mtime=0)
    if data != raw and "--save" in sys.argv:
        payload = dict(branch="reports",message="更新五家初赔历史赛果",content=base64.b64encode(data).decode())
        if old:
            payload["sha"]=old
        result=archive.api("/contents/"+FILE,"PUT",payload)
        if read(result["content"]["sha"])!=data:
            raise ValueError("回读不一致")
    if failures:
        raise RuntimeError("部分比赛日仍需补查")

if __name__=="__main__":
    main()
