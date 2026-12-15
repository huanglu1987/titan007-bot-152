"""球探公开赛事数据。只解释静态数据，不执行页面脚本。时间为北京时间。"""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
from lxml import html

ZONE = ZoneInfo("Asia/Shanghai")


def TODAY():
    return datetime.now(ZONE).date()


EU_URL = "https://1x2d.titan007.com/{}.js"
AS_URL = "https://m.titan007.com/Analy/Analysis/{}.htm"
BASE = "https://bf.titan007.com/football/{}_{:%Y%m%d}.htm"
_headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/135.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
}
_http = httpx.Client(headers=_headers, timeout=httpx.Timeout(15, connect=7), follow_redirects=False)
_lock = threading.Lock()
_last_req = {}


def get(url, tries=3):
    host = url.split("/")[2]
    last = ""
    for attempt in range(tries):
        with _lock:
            now = time.monotonic()
            start = max(now, _last_req.get(host, 0) + 0.29)
            _last_req[host] = start
        if start > now:
            time.sleep(start - now)
        try:
            r = _http.get(url)
            if r.status_code == 200 and len(r.content) > 100:
                return r.content
            last = f"HTTP {r.status_code} / {len(r.content)} bytes"
            if r.status_code in (401, 403, 404, 410, 429, 451):
                break
        except httpx.HTTPError as exc:
            last = type(exc).__name__
        if attempt + 1 < tries:
            time.sleep(1.3 * (attempt + 1))
    raise ValueError(f"{host} {last}")


def parse_calendar(raw, day, finished):
    s = raw.decode("gb18030" if b"gb2312" in raw[:600].lower() else "utf-8-sig", "replace")
    doc = html.fromstring(s)
    rows = doc.xpath('//table[@id="table_live"]//tr[@sid]')
    if not rows:
        raise ValueError("页面未返回赛程表")
    out = []
    for r in rows:
        if len(r) < 6 or not r.get("sid", "").isdigit():
            continue
        fields = [v.text_content().strip() for v in r[:6]]
        league, stamp, status, home, score, away = fields
        tm = re.fullmatch(r"(?:(\d{1,2})-)?(\d{1,2})[日 ]\s*(\d{1,2}):(\d\d)", stamp)
        if not tm:
            continue
        month, num, h, m = (int(x or 0) for x in tm.groups())
        dt = next(
            (
                d
                for d in (day, day + timedelta(days=1), day - timedelta(days=1))
                if d.day == num and month in (0, d.month)
            ),
            None,
        )
        if not dt or h > 23 or m > 59:
            continue
        result = re.fullmatch(r"(\d+)\s*[-:]\s*(\d+)", score)
        if finished and (status != "完" or not result):
            continue
        neutral = int("(中)" in home + away or "（中）" in home + away)

        def clean(t):
            return re.sub(r"\[[^\]]*\]|[（(]中[）)]|\s+", "", t).strip()

        home, away = map(clean, (home, away))
        if not home or not away:
            continue
        lid, _, flag = r.get("name", "").partition(",")
        item = {
            "sid": int(r.get("sid")),
            "at": f"{dt} {h:02d}:{m:02d}",
            "lg": lid,
            "league": re.sub(r"\s+", "", league),
            "home": home,
            "away": away,
            "neutral": neutral,
            "major": int(flag == "1"),
            "page": day.isoformat(),
        }
        if finished:
            item["hg"], item["ag"] = map(int, result.groups())
        elif status or score not in ("", "-", "vs", "VS"):
            item["status"] = status or "非未开赛"
        out.append(item)
    if not out:
        raise ValueError("没有可确认的比赛行")
    return out


def calendar(day, finished=False, tries=3):
    return parse_calendar(get(BASE.format("Over" if finished else "Next", day), tries), day, finished)


PRIMARY = {
    "281": "Bet 365",
    "115": "William Hill",
    "177": "Pinnacle",
    "545": "Crown",
    "1017": "BetVictor",
    "82": "Ladbrokes",
    "104": "Interwetten",
    "255": "Bwin",
    "386": "Unibet",
    "80": "Macauslot",
}
ALTERNATES = {
    "16": "10BET",
    "474": "Sbobet",
    "90": "Easybets",
    "18": "12bet",
    "976": "18Bet",
    "665": "Betsson",
    "482": "Betway",
    "1047": "1xBet",
    "1377": "Betano",
    "800": "Marathon",
    "659": "Wewbet",
    "843": "TonyBet",
    "1370": "20Bet",
    "1229": "22Bet",
}
EU = PRIMARY | ALTERNATES
ASIAN = {"3": "Crown", "8": "Bet365", "14": "Vcbet", "31": "Sbobet", "22": "10Bet"}


def eu_open(raw, match):
    s = raw.decode("utf-8-sig", "replace")
    sid = re.search(r"\bScheduleID\s*=\s*(\d+)", s)
    if not sid or int(sid[1]) != match["sid"]:
        raise ValueError("欧赔比赛编号不符")
    mt = re.search(r'\bMatchTime="(\d+),(\d+)-1,(\d+),(\d+),(\d+),(\d+)"', s)
    cutoff = match["at"]
    if mt:
        at = (datetime(*map(int, mt.groups())) + timedelta(hours=8)).strftime("%Y-%m-%d %H:%M")
        if at != match["at"]:
            names = [re.search(r"\b" + side + r'team_cn="([^"]*)"', s) for side in ("home", "guest")]
            gap = abs((datetime.fromisoformat(at) - datetime.fromisoformat(match["at"])).total_seconds())
            if gap > 1200 or any(
                not t or re.sub(r"\s+", "", t[1]) != match[side] for t, side in zip(names, ("home", "away"))
            ):
                raise ValueError("欧赔开赛时间不符 " + at)
            cutoff = min(at, match["at"])

    def lines(name):
        line = re.search(r"\bvar " + name + r"\s*=\s*(?:new )?Array\((.*?)\);", s)
        return re.findall(r'"([^"]+)"', line[1]) if line else []

    records = lines("game")
    if not records and "var game" not in s:
        raise ValueError("无欧赔表")
    times = {}
    for d in lines("gameDetail"):
        key, _, vs = d.partition("^")
        oldest = vs.rstrip(";").rsplit(";", 1)[-1].split("|")
        if (
            len(oldest) >= 8
            and re.fullmatch(r"\d{4}", oldest[7])
            and re.fullmatch(r"\d\d-\d\d \d\d:\d\d", oldest[3])
        ):
            times[key] = oldest[7] + "-" + oldest[3]
    data = {}
    for record in records:
        t = record.split("|")
        if len(t) < 10 or t[0] not in EU:
            continue
        op_time = times.get(t[1])
        if op_time and op_time >= cutoff:
            continue
        try:
            triple = list(map(float, t[3:6]))
        except ValueError:
            continue
        if min(triple) > 1.0 and max(triple) <= 1000 and 0.93 <= sum(1 / x for x in triple) <= 1.4:
            data[t[0]] = triple + [op_time]
    selected = {k: v for k, v in data.items() if k in PRIMARY}
    for code in ALTERNATES:
        if len(selected) >= 6:
            break
        if code in data:
            selected[code] = data[code]
    return {"eu": selected, "listed_time": at if mt else None, "panel": 2}


def asian_open(raw, match):
    s = raw.decode("utf-8-sig", "replace")

    def read_var(name):
        m = re.search(r"\bvar\s+" + name + r"\s*=\s*", s)
        if not m:
            raise ValueError("页面缺少 " + name)
        return json.JSONDecoder().raw_decode(s, m.end())[0]

    o = read_var("freshJsonData") or {}
    if str(o.get("scheduleId")) != str(match["sid"]):
        raise ValueError("亚盘比赛编号不符")
    data = {"ah": {}, "ou": {}}
    for key in ("sbOdds", "bet365Odds", "vcbetOdds", "sbobetOdds", "bet10Odds"):
        for line in (o.get(key) or {}).get("sbOdds") or []:
            kind = {"ASIAN": "ah", "OU": "ou"}.get(line.get("kind"))
            odds = line.get("odds") or {}
            cid = str(odds.get("companyId"))
            if not kind or cid not in ASIAN:
                continue
            try:
                h, g, a = [float(odds["first" + side + "Odds"]) for side in ("Home", "Draw", "Away")]
            except (KeyError, TypeError, ValueError):
                continue
            if (
                0 < h <= 5
                and 0 < a <= 5
                and -10 <= g <= 12
                and (kind != "ou" or g > 0)
                and abs(g * 4 - round(g * 4)) < 1e-6
            ):
                data[kind][cid] = [h, g, a]
    return data


def quote(match, kind, tries=3):
    eu = kind == "eu"
    raw = get((EU_URL if eu else AS_URL).format(match["sid"]), tries)
    data = (eu_open if eu else asian_open)(raw, match)
    data["fetched"] = datetime.now(ZONE).isoformat(timespec="seconds")
    return data
