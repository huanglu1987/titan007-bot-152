"""Grade only the prior official noon CSV. Never call a prediction model."""
import csv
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


def metric(hit,n):
    return f"{hit}/{n}（{hit/n:.2%}）" if n else "暂无可结算场次"


def grade(day, rows, finals):
    title = f"昨日正式午报 · {day} 12:00 至 {day+timedelta(days=1)} 12:00 前（北京时间）"
    if not rows:
        return [title,"当日正式午报无预测。"]
    seen = set()
    results = {}
    for f in finals:
        k = (int(f["sid"]), f["at"], str(f["lg"]), f["league"], f["home"], f["away"])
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
                ("合并单选",lambda r:r["推荐等级"] in ("重点推荐","普通推荐") and not double(r)),
                ("双选覆盖",double),
                ("暂不推荐组原首选",lambda r:r["分级建议"]=="暂不推荐"),
            ):
                done=[(r,t) for r,t in settled if belongs(r)]
                lines.append(f"{label} {sum(map(belongs,rows))} 场，命中 {metric(sum(mixed_hit(r,t) for r,t in done),len(done))}。")
    elif "57L首选" in rows[0]:
        if any(r.get("57L首选") not in PICKS for r in rows):
            raise ValueError("57L 预测记录不完整")
        lines.append("57L 正式首选 "+metric(sum(r["57L首选"]==t for r,t in settled),len(settled))+"。")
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


def summary(today,folder,cache):
    day=today-timedelta(days=1)
    try:
        rows=official(day,folder,cache)
        dates={(datetime.fromisoformat(r["开赛时间(北京)"])-timedelta(hours=10)).date() for r in rows}
        def fetch(d):
            try:
                return titan.calendar(d,True,tries=2)
            except (OSError,ValueError,RuntimeError,httpx.HTTPError):
                return []
        with ThreadPoolExecutor(2) as pool:
            finals=[r for group in pool.map(fetch,sorted(dates)) for r in group]
        return grade(day,rows,finals)
    except Exception as exc:
        print("昨日统计待核",type(exc).__name__,file=sys.stderr)
        return [f"昨日正式午报 · {day} 预测或赛果暂无法核实，准确率待核。"]
