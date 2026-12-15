"""按球探比赛号抽取初盘。进行可复现分层抽样，不使用赛果或盘口数值选场。"""

import argparse
import hashlib
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from download import read, write
from titan import quote


def chosen(row, n=1000, *, expand=True):
    if row["at"] < "2024-08-01" or "室内" in row["league"] or "沙滩" in row["league"]:
        return False
    v = int(hashlib.sha256(str(row["sid"]).encode()).hexdigest()[:8], 16) % 1000
    lid = row["lg"]
    if lid in ["36", "8", "11", "31", "34"]:
        return v < n
    if row["at"] < "2025-08-01":
        return False
    if lid in [
        "37",
        "9",
        "33",
        "16",
        "23",
        "21",
        "25",
        "4",
        "15",
        "60",
        "103",
        "113",
        "5",
        "30",
        "29",
        "140",
        "26",
        "22",
        "2",
        "284",
        "39",
        "3",
        "6",
        "27",
        "124",
        "292",
    ]:
        # 扩展核验先锁定模型，再补取这 26 个赛事在留出期的其余比赛。
        return v < (n if expand and row["at"] >= "2026-10-01" else min(n, 132))
    if row["major"] and lid not in ("41", "1366"):
        return v < min(n, 11)
    return False


def fetch_all(folder, rows, kinds=("eu", "ah")):
    t0 = time.time()
    folder.mkdir(parents=True, exist_ok=True)
    errors = Counter()
    totals = Counter()

    def job(row, k, path):
        try:
            data = quote(row, k)
            data.update(sid=row["sid"], at=row["at"])
            write(path, [data])
            return f"{k}_{len(data[k])}"
        except (ValueError, OSError) as exc:
            return "error " + str(exc)[:95]

    todo = {}
    with ThreadPoolExecutor(5) as eu, ThreadPoolExecutor(5) as ah:
        for row in rows:
            for k in kinds:
                p = folder / f"{row['sid']}-{k}.gz"
                if not p.exists():
                    todo[(eu if k == "eu" else ah).submit(job, row, k, p)] = (row["sid"], k)
        print("tasks", len(todo), flush=True)
        for i, f in enumerate(as_completed(todo), 1):
            result = f.result()
            totals[result.split()[0]] += 1
            if result.startswith("error"):
                errors[result] += 1
                if errors[result] <= 3:
                    print(todo[f], result, flush=True)
            if i % 100 == 0 or i == len(todo) or i == 20:
                print(
                    datetime.now().strftime("%H:%M:%S"),
                    i,
                    len(todo),
                    int(time.time() - t0),
                    totals.most_common(12),
                    flush=True,
                )
        print("errors", errors.most_common(15), flush=True)


def load(folder):
    if folder.is_file():
        source = read(folder)
    else:
        source = (r for path in sorted(folder.glob("*.gz")) for r in read(path))
    by_id = {}
    conflicts = set()
    for r in source:
        sid = r["sid"]
        if sid in by_id and any(r[k] != by_id[sid][k] for k in ("at", "home", "away", "hg", "ag")):
            conflicts.add(sid)
        by_id[sid] = r
    for sid in conflicts:
        del by_id[sid]
    return sorted(by_id.values(), key=lambda r: (r["at"], r["sid"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("history", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--extension-only", action="store_true", help="仅补取后续核验所需比赛")
    args = ap.parse_args()
    rows = [
        r
        for r in load(args.history)
        if chosen(r, args.limit) and (not args.extension_only or not chosen(r, expand=False))
    ]
    rows.sort(key=lambda r: hashlib.md5(str(r["sid"]).encode()).hexdigest())
    print(len(rows), Counter(r["league"] for r in rows).most_common(12), flush=True)
    fetch_all(args.dst, rows)
