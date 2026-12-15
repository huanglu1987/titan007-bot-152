"""按北京时间查询未来赛程并生成胜平负概率。"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta

import numpy as np
from band_view import COLUMNS as BAND_COLUMNS, columns as band_columns
from context_form import context_features
from dataset import DIR, HISTORY, csv_safe
import bot11
import bot12
import bot14
from bot14 import annotate
from download import dates, read
from model import LABELS, history_features, quality
from signals import infer
from titan import AS_URL, ASIAN, BASE, EU, EU_URL, ZONE, calendar, eu_open, get, quote

ROOT = DIR.parent.parent / "work" if DIR.parent.name == "outputs" else DIR
CACHE = ROOT / "runtime"
RESULTS = DIR / "查询结果"
FMT = "%Y-%m-%d %H:%M"
HELP = "请输入北京时间，如 2026-12-13 22:00、明天 22:00-02:00 或 2026-12-13。"


def now():
    return datetime.now(ZONE).replace(tzinfo=None)


def parse_query(s, reference=None):
    reference = reference or now()
    today = reference.date()
    s = unicodedata.normalize("NFKC", s.strip()).replace("北京时间", "").strip()
    s = re.sub(
        r"(?<=\d)日", " ", s.replace("年", "-").replace("月", "-").replace("/", "-")
    )
    s = re.sub(
        r"(\d{1,2})[点时](半|\d{1,2}分?)?",
        lambda m: (
            m[1] + ":" + ("30" if m[2] == "半" else (m[2] or "00").strip("分").zfill(2))
        ),
        s,
    )
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"^(\d{4})(\d\d)(\d\d)(?=\s|$)", r"\1-\2-\3", s)
    for key, i in (("今天", 0), ("明天", 1), ("后天", 2), ("今日", 0), ("明日", 1)):
        s = s.replace(key, str(today + timedelta(days=i)) + " ")

    def period(m):
        h = int(m[2])
        if h > 23:
            raise ValueError("小时须在 0 至 23 之间")
        if m[1] in ("下午", "晚上", "晚间", "晚") and h < 12:
            h += 12
        if m[1] == "凌晨" and h == 12:
            h = 0
        return f"{h:02d}:"

    s = re.sub(r"(上午|下午|晚上|晚间|凌晨|晚)\s*(\d{1,2}):", period, s)
    ds = r"(?:(\d{4})-)?(\d{1,2})-(\d{1,2})"
    hm = r"(\d{1,2}):(\d{2})"
    mt = re.fullmatch(
        ds
        + r"(?:\s*"
        + hm
        + r"(?:\s*(?:至|到|~|—|–|-)\s*(?:(次日)|"
        + ds
        + r")?\s*"
        + hm
        + r")?)?",
        s.strip(),
    )
    if not mt:
        raise ValueError(HELP)
    y, mo, d, h, m, nxt, ey, em, ed, eh, emin = mt.groups()
    base = date(int(y or today.year), int(mo), int(d))
    if not y and base < today and (today - base).days > 180:
        base = base.replace(year=base.year + 1)

    def clock(day, h, m):
        if h == "24" and m == "00":
            return datetime.combine(day + timedelta(days=1), datetime.min.time())
        return datetime(day.year, day.month, day.day, int(h), int(m))

    start = clock(base, h or "00", m or "00")
    if h is None:
        stop = start + timedelta(days=1, minutes=-1)
    elif not eh:
        stop = start
    else:
        finish = (
            date(int(ey or base.year), int(em), int(ed))
            if ed
            else base + timedelta(days=int(bool(nxt)))
        )
        stop = clock(finish, eh, emin)
        if not ed and not nxt and stop < start:
            stop += timedelta(days=1)
        if stop < start:
            raise ValueError("结束时间早于开始时间，请核对日期。")
    if stop <= reference:
        raise ValueError("该时间已过。只预测尚未开赛的比赛。")
    return start, stop


def cache_put(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def cache_get(path, ttl):
    try:
        if 0 <= time.time() - path.stat().st_mtime < ttl:
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    return None


def fixtures(start, stop, league="", refresh=False, reference=None):
    current = reference or now()
    t = max(start, current)
    # 球探赛事日跨到次日上午，10 点附近重叠查询。
    first = t.date() - timedelta(days=int(t.hour < 11))
    last = stop.date() - timedelta(days=int(stop.hour < 10))
    issues = []
    by_id = {}
    bad = set()
    excluded = Counter()

    def fetch(day):
        p = CACHE / "next" / f"{day}.json"
        rows = None if refresh else cache_get(p, 180)
        if not rows:
            rows = calendar(day)
            cache_put(p, rows)
        return rows

    with ThreadPoolExecutor(3) as pool:
        jobs = {pool.submit(fetch, day): day for day in dates(first, last)}
        for task, day in jobs.items():
            try:
                rows = task.result()
            except (OSError, ValueError) as exc:
                issues.append(f"{day} 赛程页未取到（{exc}），可能尚未公布或连接受限")
                continue
            for row in rows:
                sid = row["sid"]
                if (
                    row.get("status")
                    or "室内" in row["league"]
                    or "沙滩" in row["league"]
                ):
                    bad.add(sid)
                if not start.strftime(FMT) <= row["at"] <= stop.strftime(FMT):
                    continue
                if league and row["league"] not in re.split(r"[,，、| /]+", league):
                    continue
                if row["at"] <= current.strftime(FMT):
                    excluded["已到开赛时间"] += 1
                    continue
                if sid in by_id and any(
                    by_id[sid][k] != row[k] for k in ("at", "home", "away")
                ):
                    bad.add(sid)
                by_id[sid] = row
    for sid in bad:
        r = by_id.pop(sid, None)
        if r:
            excluded[r.get("status", "赛程冲突或非场地足球")] += 1
    return (
        sorted(
            by_id.values(), key=lambda r: (r["at"], -r["major"], r["league"], r["sid"])
        ),
        issues,
        excluded,
    )


def fetch_price(row, k, refresh):
    path = CACHE / "odds" / f"{row['sid']}_{k}.json"
    val = None if refresh or k == "eu" else cache_get(path, 900)
    if (
        val
        and val["at"] == row["at"]
        and val[k]
        and (k != "eu" or val.get("panel") == 2 or len(val[k]) >= 6)
    ):
        return val
    if row["at"] <= now().strftime(FMT):
        raise ValueError("已到开赛时间")
    if k == "eu":
        raw = get(EU_URL.format(row["sid"]))
        data = eu_open(raw, row)
        if data["listed_time"] and data["listed_time"] != row["at"]:
            raise ValueError("欧赔开球时间不匹配")
        fetched = datetime.now(ZONE)
        data["fetched"] = fetched.isoformat(timespec="seconds")
        data["pre"] = bot11.engine().live7.last_quotes(raw, data["eu"], fetched.strftime(FMT))
    else:
        data = quote(row, k)
    data.update(at=row["at"], sid=row["sid"])
    if data[k]:
        cache_put(path, data)
    return data


MIN_EU = 5


def valid_euro(row):
    """一家公司只计一组完整初赔。时间缺失、晚于抓取或已开球的报价不计。"""
    cutoff = row.get("forecast_at", "")[:16]
    if row.get("eu_fetched"):
        fetched = datetime.fromisoformat(row["eu_fetched"]).astimezone(ZONE).strftime(FMT)
        cutoff = min(cutoff, fetched) if cutoff else fetched
    valid = {}
    for cid, quote_ in row.get("eu", {}).items():
        if cid not in EU or not isinstance(quote_, (list, tuple)) or len(quote_) != 4:
            continue
        a, b, c, stamp = quote_
        if not isinstance(stamp, str) or len(stamp) != 16:
            continue
        try:
            opened = datetime.fromisoformat(stamp).strftime(FMT)
        except ValueError:
            continue
        if opened != stamp or opened >= row["at"] or (cutoff and opened > cutoff):
            continue
        odds = (a, b, c)
        if not all(isinstance(x, (int, float)) and 1.0 < x <= 1000 for x in odds):
            continue
        if 0.93 <= sum(1 / x for x in odds) <= 1.4:
            valid[cid] = quote_
    return valid


def enough_euro(row):
    return len(valid_euro(row)) >= MIN_EU


def below_threshold(row):
    return not enough_euro(row) and not row.get("price_late")


def market_counts(rows):
    five = sum(len(r["eu"]) == MIN_EU for r in rows)
    return f"有效欧赔至少 {MIN_EU} 家共 {len(rows)} 场，其中恰好 {MIN_EU} 家 {five} 场。"


def omitted_note(rows):
    failed = sum(any("欧赔未取到" in s for s in r.get("notes", [])) for r in rows)
    text = f"已忽略 {len(rows)} 场有效欧赔不足 {MIN_EU} 家的比赛，不计入预测。公司集合以对应午报日 12 点前已开赔且查询时可见为准。"
    if failed:
        text += f"其中 {failed} 场欧赔页未取到。"
    return text


def fill_prices(rows, refresh=False):
    jobs = {}
    with ThreadPoolExecutor(5) as eu, ThreadPoolExecutor(5) as ah:
        for r in rows:
            r.update(eu={}, ah={}, ou={}, notes=[], price_late=False)
            for k in ("eu", "ah"):
                jobs[(eu if k == "eu" else ah).submit(fetch_price, r, k, refresh)] = (
                    r,
                    k,
                )
        for i, job in enumerate(as_completed(jobs), 1):
            r, k = jobs[job]
            title = "欧赔" if k == "eu" else "亚盘"
            try:
                data = job.result()
                if data["sid"] != r["sid"] or data["at"] != r["at"]:
                    raise ValueError("本地记录不匹配")
                if (
                    datetime.fromisoformat(data["fetched"])
                    .astimezone(ZONE)
                    .strftime(FMT)
                    >= r["at"]
                ):
                    raise ValueError("报价并非在开球前获取")
                for key in ("eu",) if k == "eu" else ("ah", "ou"):
                    r[key] = data[key]
                r[k + "_fetched"] = data["fetched"]
                if k == "eu":
                    r["pre"] = data["pre"]
                if not data[k]:
                    r["notes"].append(title + "无可用初盘")
            except (OSError, ValueError) as exc:
                if k == "eu" and str(exc) in ("已到开赛时间", "报价并非在开球前获取"):
                    r["price_late"] = True
                r["notes"].append(title + "未取到 " + str(exc)[:95])
            if len(rows) > 45 and i % 150 == 0:
                print(f"初盘请求已处理 {i}/{len(jobs)}", file=sys.stderr, flush=True)


def history_at(rows, cutoff, reference):
    leagues = {r["lg"] for r in rows}
    selected = {r["sid"]: r for r in read(HISTORY) if r["lg"] in leagues}
    issues = []

    # 查询时补齐上次训练之后的完场记录，基础模型系数保持不变。
    def fetch(day):
        p = CACHE / "finished" / f"{day}.json"
        ls = cache_get(p, 600 if (reference.date() - day).days <= 2 else 10**9)
        if not ls:
            ls = calendar(day, True)
            cache_put(p, ls)
        return ls

    days = dates(
        date.fromisoformat(cutoff) + timedelta(days=1),
        reference.date() - timedelta(days=1),
    )
    with ThreadPoolExecutor(3) as pool:
        for job, day in {pool.submit(fetch, d): d for d in days}.items():
            try:
                for r in job.result():
                    if r["lg"] in leagues and r["at"] < reference.strftime(FMT):
                        selected[r["sid"]] = r
            except (ValueError, OSError):
                issues.append(day)
    missing = (
        []
        if not issues
        else [
            f"有 {len(issues)} 个新增比赛日的历史数据未取到，最近一次缺失为 {max(issues)}"
        ]
    )
    return sorted(selected.values(), key=lambda r: (r["at"], r["sid"])), missing


def percentages(prob):
    v = np.asarray(prob) * 1000
    nums = np.floor(v).astype(int)
    missing = 1000 - int(nums.sum())
    nums[np.argsort(-(v - nums))[:missing]] += 1
    return [f"{q / 10:.1f}%" for q in nums]


def forecast(rows, reference=None, refresh=False):
    spec = json.loads((DIR / "model.json").read_text(encoding="utf-8"))
    reference = reference or now()
    # 临场成交须早于报价。复用同一份成交给十一代对照，禁止事后补入。
    near = [r for r in rows if 600 <= (datetime.fromisoformat(r["at"]) - reference).total_seconds() <= 1200]
    money, market_notes = bot11.activity(near) if near else ({}, [])
    with ThreadPoolExecutor(1) as pool:
        histjob = pool.submit(history_at, rows, spec["meta"]["last_page"], reference)
        fill_prices(rows, refresh)
        hist, issues = histjob.result()
    for r in rows:
        bot11.opening(r, valid_euro(r))
    rows = [r for r in rows if len(r["eu"]) >= MIN_EU]
    if not rows:
        return [], issues, now()
    rows.sort(key=lambda r: (r["at"], r["sid"]))
    # 在报价对照推理之前锁定正式概率及首选。对照模型无权重排首选。
    x = bot12.matrix(hist, rows)
    p, picks, trained = bot12.from_matrix(x)
    features = history_features(hist, rows)
    ctx = context_features(hist, rows)
    _, form, independent = infer(spec, rows, features, ctx)
    near_ids = {r["sid"] for r in near}
    other = [r for r in rows if r["sid"] not in near_ids]
    more, notes = bot11.activity(other) if other else ({}, [])
    old, _, market_issues = bot11.predict(rows, market=(money | more, market_notes + notes))
    for r, pick, q, features14 in zip(rows, picks, old, x, strict=True):
        r["first12"] = int(pick)
        r["probs11"] = q.tolist()
        r["_x14"] = features14.tolist()
    issues.extend(market_issues)
    if not np.all(np.isfinite(p)) or not np.allclose(p.sum(axis=1), 1) or (p < 0).any():
        raise ValueError("模型概率校验失败")
    out = []
    generated = now()
    for r, vector, h, pure, alt in zip(rows, p, features, form, independent):
        if r["at"] <= generated.strftime(FMT):
            continue
        r.update(
            probs=vector.tolist(),
            form_probs=pure.tolist(),
            alt_probs=alt,
            pick=LABELS[vector.argmax()],
            text=percentages(vector),
            quality=quality(r, h),
            trained=trained,
            model_version=bot14.VERSION,
            outcome_version=bot12.VERSION,
        )
        r["gap"] = float(np.sort(vector)[-1] - np.sort(vector)[-2])
        r["samples"] = int(h[13])
        if h[13] < 3:
            r["notes"].append("至少一队近半年同赛事记录不足3场")
        if r["ah"] and not (r["ou"].keys() & r["ah"].keys()):
            r["notes"].append("同公司大小球缺失，未做逐公司进球估计")
        out.append(r)
    issues.extend(bot14.assess(out, money))
    generated = now()
    remaining = [r for r in out if r["at"] > generated.strftime(FMT)]
    if len(remaining) != len(out):
        issues.extend(bot14.assess(remaining, money))
    out = remaining
    annotate(out, spec["policy"])
    return out, issues, generated


def export_csv(path, rows, generated):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        cols = [
            "开赛时间(北京)",
            "赛事",
            "主队",
            "客队",
            "首选",
            "主胜",
            "平局",
            "客胜",
            "初盘覆盖",
            "欧赔家数",
            "亚盘家数",
            "大小球家数",
            "第一与第二概率差",
            "中立场",
            "抓取说明",
            "比赛ID",
            "预测时间(北京)",
            "赛程页",
            "欧赔页",
            "亚洲初盘页",
            "欧赔采集时间",
            "亚盘采集时间",
            "模型版本",
            "训练时间(北京)",
            "选择方式",
            "预测",
            "次选",
            "预测覆盖概率",
            "最低平均初赔项",
            "与初赔比较",
            "同场同项数对照",
            "概率最高项",
            "平局选择说明",
            "首选相对初赔变化(百分点)",
            "低赔项概率下调(百分点)",
            "纯战绩主胜",
            "纯战绩平局",
            "纯战绩客胜",
            "不用欧赔主胜",
            "不用欧赔平局",
            "不用欧赔客胜",
            "去水欧赔主胜",
            "去水欧赔平局",
            "去水欧赔客胜",
            "主胜平均初赔",
            "平局平均初赔",
            "客胜平均初赔",
        ]
        cols += [
            f"{name}·{side}"
            for name in EU.values()
            for side in ("胜", "平", "负", "最早明细时间")
        ]
        cols += [
            f"{name}·{side}"
            for sides in [
                ("主水", "让球(正主让)", "客水"),
                ("大球水位", "进球数", "小球水位"),
            ]
            for name in ASIAN.values()
            for side in sides
        ]
        cols.extend(BAND_COLUMNS)
        cols.extend(["十一代报价依据", "近期参考公司数", "近24小时达标成交笔数", "成交采集时间", "成交市场ID"])
        cols.extend(["十一代对照首选", "十一代主胜", "十一代平局", "十一代客胜",
                     "低赔球队不胜概率", "低赔球队输球概率", "同向但胜率未过半"])
        current = rows and rows[0].get("model_version") == bot14.VERSION
        if current:
            cols.extend(bot14.COLUMNS)
        w.writerow(cols)
        for r in rows:
            values = [
                r["at"],
                r["league"],
                r["home"],
                r["away"],
                r["pick"],
                *r["text"],
                r["quality"],
                len(r["eu"]),
                len(r["ah"]),
                len(r["ou"]),
                f"{r['gap']:.1%}",
                "是" if r["neutral"] else "否",
                " / ".join(sorted(r["notes"])),
                r["sid"],
                str(generated)[:19],
                BASE.format("Next", date.fromisoformat(r["page"])),
                f"https://1x2.titan007.com/oddslist/{r['sid']}.htm",
                AS_URL.format(r["sid"]),
                r.get("eu_fetched"),
                r.get("ah_fetched"),
                r["model_version"],
                r["trained"],
                "双选" if r["second"] else "单选",
                r["choice"],
                r["second"],
                f"{r['combined']:.1%}",
                r["favorite"],
                r["notice"],
                r["comparison"],
                r["raw_pick"],
                r["draw_note"],
                round(r["edge"] * 100, 3) if r["edge"] is not None else "",
                round(r["favorite_drop"] * 100, 3)
                if r["favorite_drop"] is not None
                else "",
                *percentages(r["form_probs"]),
                *(percentages(r["alt_probs"]) if r["alt_probs"] else [""] * 3),
                *(percentages(r["market_probs"]) if r["market_probs"] else [""] * 3),
                *(
                    [round(v, 4) for v in r["market_avgs"]]
                    if r["market_avgs"]
                    else [""] * 3
                ),
            ]
            for k, lookup, n in [("eu", EU, 4), ("ah", ASIAN, 3), ("ou", ASIAN, 3)]:
                for code in lookup:
                    values += r[k].get(code, [""] * n)
            values.extend(band_columns(r))
            values.extend(r.get(k) for k in ("quote_mode", "peers11", "trades11", "money_at", "market_id"))
            values.extend([LABELS[r["first11"]] if "first11" in r else "",
                           *(percentages(r["probs11"]) if r.get("probs11") else [""]*3),
                           *(f"{r[k]:.2%}" if r.get(k) is not None else "" for k in ("no_win", "loss")),
                           ("是" if r.get("uncertain") else "否") if r.get("no_win") is not None else ""])
            if current:
                values.extend(bot14.columns(r))
            assert len(values) == len(cols)
            w.writerow(list(map(csv_safe, values)))


def draw_summary(rows):
    picks = sum(r["pick"] == "平局" for r in rows)
    other = sum(r["second"] == "平局" for r in rows)
    moved = sum(r["draw_note"] == "平局优先" for r in rows)
    print(
        f"首选平局 {picks} 场（其中接近时平局优先 {moved} 场），次选平局 {other} 场，合计含平局 {picks + other} 场。"
    )
    print(bot14.INFO)
    print(bot14.summary(rows))
    print(bot12.INFO)
    print(bot12.DRAW_INFO)
    print(bot12.summary(rows))
    print(bot11.summary(rows))


def highlights(rows, limit):
    def key(r):
        return r["probs"][1]

    first = sorted((r for r in rows if r["pick"] == "平局"), key=key, reverse=True)
    second = sorted((r for r in rows if r["second"] == "平局"), key=key, reverse=True)
    special = sorted(
        (r for r in rows if r["second"] or r["notice"] in ("首选不同", "热门下调")),
        key=lambda r: (
            r["comparison"] not in ("低赔未入选", "改选高赔项"),
            r["notice"] != "首选不同",
        ),
    )
    seen = {}
    for r in (
        [r for r in rows if r.get("opportunity", {}).get("direction")]
        + first[: max(2, limit // 3)]
        + second[: max(1, limit // 4)]
        + special
        + first
        + rows
    ):
        seen.setdefault(r["sid"], r)
        if len(seen) >= limit:
            break
    return sorted(seen.values(), key=lambda r: r["at"])


def print_table(rows):
    print(
        "|北京时间|赛事|主队|客队|主胜|平局|客胜|首选|次选|独立模拟机会|概率最高项|平局判断|最低初赔项|低赔球队不胜/输球|对照|同场同项数对照|欧/亚家数|数据|最低初赔 / 差距|"
    )
    print("|---|---|---|---|---:|---:|---:|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        bands = band_columns(r)
        fields = [
            r["at"][5:],
            r["league"],
            r["home"] + ("（中）" if r["neutral"] else ""),
            r["away"],
            *r["text"],
            r["pick"],
            r["second"] or "—",
            bot14.describe(r),
            r["raw_pick"],
            r["draw_note"] or "—",
            r["favorite"],
            (f"{r['no_win']:.1%} / {r['loss']:.1%}" if r.get("no_win") is not None else "—"),
            r["notice"],
            r["comparison"],
            f"{len(r['eu'])}/{len(r['ah'])}",
            r["quality"],
            f"{bands[0]:.4f} / {bands[3]:.4f}" if bands[0] != "" else "—",
        ]
        print("|" + "|".join(x.replace("|", "／") for x in fields) + "|")


def main(query, league="", refresh=False):
    start, stop = parse_query(query)
    header = (
        "北京时间 "
        + start.strftime(FMT)
        + (f" 至 {stop:{FMT}}" if stop != start else "")
        + (" · " + league if league else "")
    )
    rows, issues, excluded = fixtures(start, stop, league, refresh)
    print(header, flush=True)
    for item in issues:
        print("注意，" + item)
    if excluded:
        print("已排除 " + "、".join(f"{k} {n} 场" for k, n in excluded.items()))
    if not rows:
        print(
            "未能确认该时段的赛程，不能据此判定没有比赛。"
            if issues
            else "已返回的赛程中没有符合条件的未开赛比赛。"
        )
        return 2 if issues else 0
    if len(rows) > 40:
        print(
            f"已查到 {len(rows)} 场，正在读取球探初盘。仅预测至少有 {MIN_EU} 家有效欧赔的场次。",
            flush=True,
        )
    out, history_issues, generated = forecast(rows, refresh=refresh)
    for item in history_issues:
        print("注意，" + item)
    omitted = [r for r in rows if below_threshold(r)]
    if omitted:
        note = omitted_note(omitted)
        print(note)
        issues.append(note)
    late = len(rows) - len(out) - len(omitted)
    if late:
        print(f"查询期间已有 {late} 场到达开赛时间，已排除。")
    if not out:
        print("没有符合条件的赛前预测。")
        return 0
    RESULTS.mkdir(exist_ok=True, parents=True)
    name = f"{start:%Y%m%d-%H%M}" + (f"至{stop:%Y%m%d-%H%M}" if start != stop else "")
    if league:
        name += "-" + re.sub(r"[^\w.-]", "_", league)[:30]
    name += f"_{generated:%Y%m%d-%H%M%S}"
    file = RESULTS / (name + ".csv")
    export_csv(file, out, generated)
    from report import export_html

    report_file = file.with_suffix(".html")
    export_html(report_file, out, header, generated, issues + history_issues)
    counts = Counter(r["quality"] for r in out)
    print(f"共 {len(out)} 场 · " + "，".join(f"{k} {v} 场" for k, v in counts.items()))
    print(f"模型 {out[0]['model_version']}，赛果权重锁定于 {out[0]['trained']}。")
    dual = sum(bool(r["second"]) for r in out)
    print(
        f"单选 {len(out) - dual} 场，双选 {dual} 场。双盘齐且首选不同于最低平均初赔的有 {sum(r['notice'] == '首选不同' for r in out)} 场。"
    )
    changes = Counter(r["comparison"] for r in out)
    print(
        f"双盘齐全时，逐场按同样项数对照平均初赔，低赔未入选 {changes['低赔未入选']} 场，"
        f"保留低赔但改选高赔项 {changes['改选高赔项']} 场，双选只换顺序 {changes['只换顺序']} 场。"
    )
    print(
        "仅次选栏有结果时才是双选。最低初赔项为各公司初赔算术平均最低的一项，战绩分歧只作提示。"
    )
    draw_summary(out)
    print("常规时间含补时。欧/亚为可用初盘公司数。")
    print(market_counts(out))
    if any("未取到" in s for r in out for s in r["notes"]):
        print("部分初盘页面未取到，明细见结果文件。")
    print_table(out if len(out) <= 50 else highlights(out, 25))
    if len(out) > 50:
        print(
            f"此处优先展示选平、双选及分歧场次，最多 25 场。完整 {len(out)} 场均已写入文件。"
        )
    print("可筛选的完整预测 " + str(report_file))
    print("原始初盘与预测明细 " + str(file))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=HELP)
    parser.add_argument("query", nargs="+")
    parser.add_argument("--league", default="")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    query = " ".join(args.query)
    league = args.league
    try:
        try:
            parse_query(query)
        except ValueError:
            if (
                not league
                and len(query.rsplit(None, 1)) == 2
                and re.search(r"[a-zA-Z\u4e00-\u9fff]", query.rsplit(None, 1)[-1])
                and not re.search(r"[:：]", query.rsplit(None, 1)[-1])
            ):
                query, league = query.rsplit(None, 1)
            else:
                raise
        sys.exit(main(query, league, args.refresh))
    except (ValueError, OverflowError) as e:
        print("未生成预测。" + str(e))
        sys.exit(2)
    except (FileNotFoundError, PermissionError) as e:
        print("无法读取模型或保存文件，请核对安装目录。" + str(e))
        sys.exit(1)
