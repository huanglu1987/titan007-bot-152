"""按日期缓存完场比分及按赛事号缓存初盘。支持断点重跑。"""

import argparse
import gzip
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path

from titan import TODAY, calendar


def write(path, items):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=4) as f:
        for r in items:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


def read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def dates(a, b):
    return [a + timedelta(days=i) for i in range((b - a).days + 1)]


def collect(folder, start, end):
    def one(day):
        path = folder / f"{day}.gz"
        if not path.exists():
            rows = calendar(day, True)
            write(path, rows)
            return len(rows)
        return 0

    todo = dates(start, end)
    random.Random(74).shuffle(todo)
    with ThreadPoolExecutor(4) as pool:
        jobs = {pool.submit(one, d): d for d in todo}
        total = errors = 0
        for i, f in enumerate(as_completed(jobs), 1):
            try:
                total += f.result()
            except (ValueError, OSError) as e:
                print(jobs[f], type(e).__name__, str(e)[:150], file=sys.stderr, flush=True)
                errors += 1
            if i % 30 == 0 or i == len(jobs):
                print(i, len(jobs), total, errors, flush=True)
    return errors


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("start", type=date.fromisoformat)
    ap.add_argument("end", type=date.fromisoformat)
    args = ap.parse_args()
    if args.end >= TODAY():
        ap.error("仅采集过去已完赛比赛")
    sys.exit(int(collect(args.folder, args.start, args.end) > 0))
