"""Grade only the prior official noon CSV. Never call a prediction model."""
import csv
import base64
import gzip
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from io import StringIO
import json
import sys
import httpx
import titan

BASE = "https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/refs/heads/reports"
PICKS = ("主胜", "平局", "客胜")
MODELS = (("29.3","首选","次选"), ("Top30","双重匹配Top30首选","Top30次选"),
          ("纯初赔","纯初赔首选","纯初赔次选"))


def official(day, folder, cache):
    # Use the local copy only after Home delivery has been confirmed.
    receipt = cache / "noon" / f"{day}.delivery.json"
    end = day + timedelta(days=1)
    csvfile = folder / f"{day:%Y%m%d}-1200至{end:%Y%m%d}-1200前.csv"
    if receipt.is_file() and csvfile.is_file():
        meta = json.loads(receipt.read_text())
        if meta.get("delivered"):
            rows = list(csv.DictReader(StringIO(csvfile.read_text(encoding="utf-8-sig"))))
            if len(rows)==meta.get("rows"):
                return rows
    with httpx.Client(timeout=5) as client:
        meta = client.get(f"{BASE}/{day}/status.json").raise_for_status().json()
        if meta["date"]!=str(day) or meta["source"] not in ("本机 ORCA","云端补跑"):
            raise ValueError("正式日期或来源不符")
        if meta["matches"]==0:
            return []
        data = client.get(f"{BASE}/{day}/matches.csv").raise_for_status().content
        rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
        if len(rows)!=meta["matches"]:
            raise ValueError("午报数量不符")
        return rows


def key(r):
    return (int(r["比赛ID"]),r["开赛时间(北京)"],r["赛事编号"],r["赛事"],r["主队"],r["客队"])


def final_key(f):
    return (int(f["sid"]), f["at"], str(f["lg"]), f["league"], f["home"], f["away"])


def cached_finals(day, cache):
    try:
        rows = json.loads((cache / "finished" / f"{day}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    finals = []
    for f in rows:
        try:
            final_key(f)
            if (f.get("page") == str(day) and type(f["hg"]) is int and type(f["ag"]) is int
                    and min(f["hg"], f["ag"]) >= 0):
                finals.append(f)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return finals


def history_database():
    """Read the existing public, already settled official-match ledger."""
    # The raw CDN can still serve the prior version after the ledger was updated.
    url = "https://api.github.com/repos/huanglu1987/titan007-bot-152/contents/clean5-history.json.gz?ref=reports"
    try:
        obj = httpx.get(url, timeout=8, headers={"Accept": "application/vnd.github+json"}).raise_for_status().json()
        if obj.get("encoding") != "base64":
            raise ValueError("历史库编码异常")
        raw = base64.b64decode(obj["content"])
    except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError):
        raw = httpx.get(f"{BASE}/clean5-history.json.gz", timeout=8).raise_for_status().content
    return json.loads(gzip.decompress(raw))


def history_finals(day):
    db=history_database()
    finals = []
    for g in db["games"].values():
        if g.get("day") != str(day) or "score" not in g:
            continue
        try:
            h, a = g["score"]
            checked = datetime.fromisoformat(g["checked"])
            at = datetime.fromisoformat(g["at"]).replace(tzinfo=titan.ZONE)
            if (type(h) is not int or type(a) is not int or min(h, a) < 0
                    or checked.tzinfo is None or checked <= at
                    or g["result"] != PICKS[0 if h > a else 2 if h < a else 1]):
                continue
            final_key(g)
            finals.append(dict(g, hg=h, ag=a))
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    return finals


def covered_keys(finals):
    scores = {}
    for f in finals:
        scores.setdefault(final_key(f), set()).add((f["hg"], f["ag"]))
    return {k for k, pairs in scores.items() if len(pairs) == 1}


def metric(hit,n):
    return f"{hit}/{n}（{hit/n:.2%}）" if n else "暂无可结算场次"


def grade(day, rows, finals):
    title = f"昨日正式午报 · {day} 12:00 至 {day+timedelta(days=1)} 12:00 前（北京时间）"
    if not rows:
        return [title,"当日正式午报无预测。"]
    seen = set()
    results = {}
    for f in finals:
        k = final_key(f)
        results.setdefault(k,set()).add((f["hg"],f["ag"]))
    settled = []
    for r in rows:
        sid,at,*_ = k = key(r)
        if (sid in seen or not f"{day} 12:00" <= at < f"{day+timedelta(days=1)} 12:00"
                or r["预测时间(北京)"][:16]>=at or r["模型版本"]!="29.3"
                or int(r["欧赔家数"])<5 or r["首选"] not in PICKS):
            raise ValueError("正式预测校验失败")
        seen.add(sid)
        pairs=results.get(k,set())
        if len(pairs)!=1:
            continue
        h,a=next(iter(pairs))
        settled.append((r,PICKS[0 if h>a else 2 if h<a else 1]))
    lines=[title, f"预测 {len(rows)} 场，已结算 {len(settled)} 场，待核 {len(rows)-len(settled)} 场。待核和未覆盖不计入准确率。"]
    if "均衡版首选" in rows[0]:
        if any(r.get("均衡版首选") not in PICKS for r in rows):
            raise ValueError("均衡版 预测记录不完整")
        lines.append("均衡版 正式首选 "+metric(sum(r["均衡版首选"]==t for r,t in settled),len(settled))+"。")
        if "推荐等级" in rows[0]:
            def double(r):
                return "＋" in r["分级建议"]
            def mixed_hit(r,t):
                return t in r["分级建议"].split("＋") if double(r) else r["均衡版首选"]==t

            for level in ("重点推荐","普通推荐"):
                done=[(r,t) for r,t in settled if r["推荐等级"]==level]
                pairs=[(r,t) for r,t in done if double(r)]
                n=sum(r["推荐等级"]==level for r in rows)
                d=sum(r["推荐等级"]==level and double(r) for r in rows)
                lines.append(f"{level} {n} 场，首选命中 {metric(sum(r['均衡版首选']==t for r,t in done),len(done))}，"
                             f"单双混合命中 {metric(sum(mixed_hit(r,t) for r,t in done),len(done))}，"
                             f"双选 {d} 场，覆盖命中 {metric(sum(mixed_hit(r,t) for r,t in pairs),len(pairs))}。")
            for label,belongs in (
                ("合并单选",lambda r:(r["推荐等级"] in ("重点推荐","普通推荐") or r.get("分歧45状态")=="已应用" or r.get("调换45状态")=="已调换") and not double(r)),
                ("双选覆盖",double),
                ("暂不推荐组原首选",lambda r:r["分级建议"]=="暂不推荐"),
            ):
                done=[(r,t) for r,t in settled if belongs(r)]
                lines.append(f"{label} {sum(map(belongs,rows))} 场，命中 {metric(sum(mixed_hit(r,t) for r,t in done),len(done))}。")
    elif "57L首选" in rows[0]:
        if any(r.get("57L首选") not in PICKS for r in rows):
            raise ValueError("57L 预测记录不完整")
        lines.append("57L 正式首选 "+metric(sum(r["57L首选"]==t for r,t in settled),len(settled))+"。")
    if any(r.get("分歧45版本") for r in rows):
        import divergence45 as d
        applied=[r for r in rows if d.metadata(r)]
        done=[(r,t) for r,t in settled if d.metadata(r)]
        direct=[(r,t) for r,t in done if d.metadata(r)['reverse']]
        lines.append(f"分级45 完全分歧实际推荐 {len(applied)} 场，双选 {sum('＋' in r['分级建议'] for r in applied)} 场，"
                     f"已结算 {len(done)} 场，混合命中 {metric(sum(t in r['分级建议'].split('＋') for r,t in done),len(done))}，"
                     f"同场原建议 {metric(sum(t in r['分歧45原建议'].split('＋') for r,t in done),len(done))}，"
                     f"Top30反向命中 {metric(sum(t in r['分级建议'].split('＋') for r,t in direct),len(direct))}，"
                     f"错误排除原方向 {sum(t==r['均衡版首选'] for r,t in direct)} 场。")
    if '调换45版本' in rows[0]:
        import swap45 as sw
        stats=sw.report_stats(rows)
        lines.append(sw.report_line(stats))
        entries=[(sw.metadata(r),t) for r,t in settled if sw.metadata(r)]
        changed=[sw.metadata(r) for r in rows if sw.metadata(r)]
        lines.append(swap_hits('昨日调换45',len(changed),entries))
    for model,first,second in MODELS:
        if first not in rows[0]:
            lines.append(f"{model} 当日未发布。")
            continue
        used=[(r,t) for r,t in settled if r.get(first) in PICKS]
        n=len(used)
        hit=sum(r[first]==t for r,t in used)
        extra=sum(r[first]!=t and r.get(second)==t for r,t in used)
        line=f"{model} 首选 {metric(hit,n)}"
        if n and second in rows[0]:
            line+=f"，含次选 {metric(hit+extra,n)}"
        if len(settled)>n:
            line+=f"，已结算中未覆盖 {len(settled)-n} 场"
        lines.append(line+"。")
    if all(k in rows[0] for _,k,_ in MODELS):
        def same(r):
            return r["首选"]==r["双重匹配Top30首选"]==r["纯初赔首选"]
        group=[(r,t) for r,t in settled if same(r)]
        lines.insert(2,f"★ 三方首选一致 {sum(map(same,rows))} 场，首选命中 {metric(sum(r['首选']==t for r,t in group),len(group))}。")
    else:
        lines.insert(2,"三模型当日未全部发布，不补算一致率。")
    return lines


def swap_hits(label,total,known):
    old=sum(v in m['old'].split('＋') for m,v in known)
    new=sum(v in m['action'].split('＋') for m,v in known)
    up=sum(v in m['action'].split('＋') and v not in m['old'].split('＋') for m,v in known)
    down=sum(v not in m['action'].split('＋') and v in m['old'].split('＋') for m,v in known)
    return (f"{label} 实际调换 {total} 场，已结算 {len(known)} 场，"
            f"同场原建议 {metric(old,len(known))}，调换后 {metric(new,len(known))}，"
            f"升双选新增命中 {up} 场、降单选损失 {down} 场、净增 {new-old:+d} 场。")


def special_ledger(day,rows,finals,db,module,name):
    ledger={}
    for key0,g in db.get(name,{}).items():
        if not str(module.START)<=g.get('day','')<=str(day):continue
        spec=g.get(name,{})
        if spec.get('version')!=module.VERSION:continue
        result=None
        try:
            h,a=g['score'];checked=datetime.fromisoformat(g['checked'])
            at=datetime.fromisoformat(g['at']).replace(tzinfo=titan.ZONE)
            if type(h) is int and type(a) is int and min(h,a)>=0 and checked.tzinfo and checked>at:
                value=PICKS[0 if h>a else 2 if h<a else 1]
                if value==g.get('result'):result=value
        except (KeyError,TypeError,ValueError):pass
        ledger[key0]=(spec,result)
    scores={}
    for g in finals:scores.setdefault(final_key(g),set()).add((g['hg'],g['ag']))
    for r in rows:
        spec=module.metadata(r)
        if not spec:continue
        k=str(day)+'/'+r['比赛ID']
        possible=scores.get(key(r),set())
        result=None
        if len(possible)==1:
            h,a=next(iter(possible));result=PICKS[0 if h>a else 2 if h<a else 1]
        previous=ledger.get(k)
        if result is None and previous and previous[0]==spec:result=previous[1]
        ledger[k]=(spec,result)
    return ledger


def divergence_cumulative(day,rows,finals):
    import divergence45 as d
    import swap45 as sw
    if day<d.START:return []
    try:
        db=history_database()
    except (OSError,ValueError,RuntimeError,KeyError,TypeError,httpx.HTTPError):
        return ["分级45及调换45累计共享赛果库暂待核，昨日独立统计仍有效。"]
    ledger=special_ledger(day,rows,finals,db,d,'divergence45')
    known=[(m,v) for m,v in ledger.values() if v is not None]
    direct=[(m,v) for m,v in known if m['reverse']]
    lines=[f"分级45 累计已登记 {len(ledger)} 场，双选 {sum('＋' in m['action'] for m,_ in ledger.values())} 场，"
            f"已结算 {len(known)} 场，混合命中 {metric(sum(v in m['action'].split('＋') for m,v in known),len(known))}，"
            f"同场原建议 {metric(sum(v in m['old'].split('＋') for m,v in known),len(known))}，"
            f"反向覆盖 {metric(sum(v in m['action'].split('＋') for m,v in direct),len(direct))}，"
            f"错误排除原方向 {sum(v==m['first'] for m,v in direct)} 场。"]
    if rows and '调换45版本' in rows[0] or db.get('swap45'):
        swaps=special_ledger(day,rows,finals,db,sw,'swap45')
        lines.append(swap_hits('累计调换45',len(swaps),[(m,v) for m,v in swaps.values() if v is not None]))
    return lines


def summary(today,folder,cache):
    day=today-timedelta(days=1)
    try:
        rows=official(day,folder,cache)
        dates = {}
        for r in rows:
            d = (datetime.fromisoformat(r["开赛时间(北京)"]) - timedelta(hours=10)).date()
            dates.setdefault(d, set()).add(key(r))

        cached_by_day = {d: cached_finals(d, cache) for d in dates}
        archived = []
        if any(not keys <= covered_keys(cached_by_day[d]) for d, keys in dates.items()):
            try:
                archived = history_finals(day)
            except (OSError, ValueError, RuntimeError, KeyError, TypeError, httpx.HTTPError) as exc:
                print(f"昨日共享历史赛果读取失败: {type(exc).__name__}", file=sys.stderr)

        def fetch(d):
            cached = cached_by_day[d]
            if dates[d] <= covered_keys(cached):
                return cached, f"{d} 完场赛果使用本机已缓存记录。"
            shared = [f for f in archived if final_key(f) in dates[d]]
            fallback = cached + shared
            if dates[d] <= covered_keys(fallback):
                return fallback, f"{d} 完场赛果已通过本机缓存及 GitHub 历史库核实。"
            try:
                fresh = titan.calendar(d, True, tries=2)
                fresh_ids = {f["sid"] for f in fresh}
                older = [f for f in fallback if f["sid"] not in fresh_ids]
                return fresh + older, None
            except (OSError, ValueError, RuntimeError, httpx.HTTPError) as exc:
                print(f"昨日完场赛果请求失败 {d}: {exc}", file=sys.stderr)
                note = "已使用可核实的历史记录，缺失场次待核。" if fallback else "当前无可用完场记录，相关场次待核。"
                return fallback, f"{d} 完场赛果联网失败，{note}"
        with ThreadPoolExecutor(2) as pool:
            sources = list(pool.map(fetch, sorted(dates)))
        finals = [r for group, _ in sources for r in group]
        return grade(day, rows, finals) + divergence_cumulative(day,rows,finals) + [note for _, note in sources if note]
    except Exception as exc:
        print("昨日统计待核",type(exc).__name__,file=sys.stderr)
        return [f"昨日正式午报 · {day} 预测或赛果暂无法核实，准确率待核。"]
