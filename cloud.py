"""仅在本机未成功归档时运行 均衡版 午报，试跑不登记正式日期。"""
import os
import json
import sys
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import archive

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "outputs/球探胜平负"))
from 定时午报 import noon
import predict as p
import bot152
import bot293


def generate(day, trial, lottery_only=False):
    start, end = noon.window(day)
    if not start <= p.now() < end or day != archive.today():
        raise RuntimeError("不在当前午报补跑时段")
    if bot293.VERSION != archive.VERSION or p.MIN_EU != 5:
        raise RuntimeError("预测入口版本或欧赔门槛已变化")
    with TemporaryDirectory() as tmp:
        p.CACHE = Path(tmp) / "cache"
        p.RESULTS = Path(tmp) / "reports"
        if lottery_only:
            noon.lottery14.run(day)
            return archive.lottery_files(day,p.RESULTS/'每日午报')
        bot152.engine().params()
        previous = () if trial else noon.previous_noon.summary(day,p.RESULTS/"每日午报",p.CACHE)
        rows, issues, exclude, missed = noon.collect(start, end, False)
        if any(not noon.valid(r,start,end) or not noon.official.eligible(r, bot293) for r in rows):
            raise RuntimeError("赛前时点或公司数不符合条件")
        if not rows and any("欧赔页未取到" in msg or "赛程页未取到" in msg for msg in issues):
            raise RuntimeError("赛程或欧赔获取失败，不能当成无比赛。" + " ".join(issues))
        if exclude:
            issues.append("球探赛程中另排除 " + str(sum(exclude.values())) + " 场状态异常或不适用的比赛。")
        with redirect_stdout(StringIO()):
            noon.publish(rows, start, end, issues, exclude, missed, previous=previous)
        noon.lottery14.run(day)
        source = "云端试跑" if trial else "云端补跑"
        files = archive.prepare(day, p.RESULTS / "每日午报", len(rows), source, issues, previous=previous)
        print("赛前预测", len(rows), "场，已过开球时间且未保留预测", len(missed), "场。")
        print(bot293.SCOPE, "恰好五家", sum(len(p.valid_euro(r)) == 5 for r in rows), "场。")
        return files


if __name__ == "__main__":
    day = date.fromisoformat(os.environ["REPORT_DAY"])
    files = generate(day, os.environ.get("TRIAL") == "true",os.environ.get('LOTTERY_ONLY')=='true')
    out = ROOT / "bundle"
    out.mkdir(exist_ok=False)
    for name, content in files.items():
        (out / name).write_bytes(content.encode())
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            if 'README.md' in files:f.write(files['README.md'])
            else:f.write(archive.lottery_section(archive.validate_lottery(day,json.loads(files['lottery14.json']))))
