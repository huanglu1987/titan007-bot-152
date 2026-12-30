"""本机和 GitHub 共用的午报校验与原子归档。只读写指定仓库的 reports 分支。"""
import csv
import base64
import hashlib
import html
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent / "outputs/球探胜平负"))
import lottery_plans as plans

REPO = "huanglu1987/titan007-bot-152"
REPO_ID = 1497829434
ZONE = ZoneInfo("Asia/Shanghai")
VERSION = "29.3"


def expected_version(day):
    return "15.2" if day.isoformat() < "2026-12-17" else VERSION


LINK = f"https://github.com/{REPO}/tree/reports"
VIEW = "https://huanglu1987.github.io/titan007-bot-152/"
GH = "/opt/homebrew/bin/gh" if sys.platform == "darwin" else "gh"


def today():
    return datetime.now(ZONE).date()


def api(path="", method="GET", data=None):
    cmd = [GH, "api", "--hostname", "github.com", "--method", method, "repos/" + REPO + path]
    if data is not None:
        cmd.extend(["--input", "-"])
    r = subprocess.run(cmd, input=json.dumps(data, ensure_ascii=False).encode() if data else None,
                       capture_output=True, timeout=45)
    if r.returncode:
        code = re.search(rb"HTTP (\d{3})", r.stderr + r.stdout[:300])
        raise RuntimeError(f"GitHub {method} {path} 失败 " + (code[1].decode() if code else "无法连接"))
    return json.loads(r.stdout)


def tree(sha):
    t = api("/git/trees/" + sha)
    if t["truncated"]:
        raise RuntimeError("报告目录读取不完整")
    return {e["path"]: e["sha"] for e in t["tree"]}


def verify_repo(info):
    if info.get("full_name") != REPO or info.get("id") != REPO_ID or info.get("fork") is not False:
        raise RuntimeError("仓库名称或编号不符，停止同步")


def state(key):
    verify_repo(api())
    head = api("/git/ref/heads/reports")["object"]["sha"]
    base = api("/git/commits/" + head)["tree"]["sha"]
    sub = tree(base).get(key)
    return head, base, tree(sub) if sub else {}


def present(files):
    return {"README.md", "status.json"} <= files.keys() and (
        {"matches.csv", "matches.html"} <= files.keys() or "empty.txt" in files)


GROUPS = ("三方一致","两方一致","三方各异","未齐")
LOTTERY_BEGIN='<!-- lottery14 -->'
LOTTERY_END='<!-- /lottery14 -->'
LOTTERY_FINAL={'complete','no_issue','closed'}
LOTTERY_START=date(2026,12,29)


def validate_lottery(day,data):
    if (data.get('schema') not in (1,2) or data.get('date')!=str(day) or data.get('model')!='均衡版' or data.get('budget')!=150
            or data.get('state') not in LOTTERY_FINAL|{'incomplete','unavailable'} or not isinstance(data.get('issues'),list)):
        raise ValueError('足彩日期、版本或预算异常')
    if not isinstance(data.get('tracking',[]),list) or not all(isinstance(x,str) for x in data.get('tracking',[])):
        raise ValueError('开奖汇总格式异常')
    if data.get('source') not in ('https://www.sporttery.cn/ctzc/zcgg/','https://www.wztc.cn/zczq/'):
        raise ValueError('足彩期次来源异常')
    generated=datetime.fromisoformat(data['generated'])
    if generated.tzinfo is not None or generated.date()!=day:raise ValueError('足彩生成日期异常')
    if re.search(r'/Users/|/home/runner/|file://|github_pat_|gh[pousr]_[A-Za-z0-9]{20}|-----BEGIN .*PRIVATE KEY',json.dumps(data,ensure_ascii=False)):
        raise ValueError('足彩报告发现本机信息或疑似凭据')
    issues=data['issues'];numbers=[]
    if data['state'] in ('no_issue','unavailable') and issues:raise ValueError('足彩无期次状态与数据不符')
    if data['state'] in ('complete','closed') and not issues:raise ValueError('足彩缺期次')
    for issue in issues:
        number=issue['number'];numbers.append(number)
        closing=datetime.fromisoformat(issue['closing'])
        if not re.fullmatch(r'\d{5}',number) or closing.date()!=day or closing.tzinfo is not None:
            raise ValueError('足彩期号或停售日期异常')
        if not issue['source'].startswith(('https://www.sporttery.cn/ctzc/zcgg/','https://www.wztc.cn/system/')):
            raise ValueError('足彩来源不是指定的公开体彩公告')
        matches=issue['matches'];state=issue['state']
        if [x['number'] for x in matches]!=list(range(1,15)) or state not in ('complete','incomplete','closed'):
            raise ValueError('足彩必须按官方顺序保留14场')
        if len({(m['league'],m['home'],m['away'],m['day']) for m in matches})!=14:
            raise ValueError('足彩赛事身份重复')
        if data['schema']==2:
            plans.validate_plans(issue,generated)
        if state=='complete' or (data['schema']==2 and issue['plans']):
            if generated>=closing:raise ValueError('足彩方案生成晚于停售')
            count=1;ids=[]
            for match in matches:
                if state!='complete' and 'sid' not in match:continue
                ids.append(match['sid']);kick=datetime.fromisoformat(match['kickoff']);forecast=datetime.fromisoformat(match['forecast_at'])
                if kick.date().isoformat()!=match['day'] or not forecast<=generated or not forecast<min(kick,closing) or kick<=generated:
                    raise ValueError('足彩赛前预测时点异常')
                probabilities=match['probabilities'];choices=match.get('choices',[])
                if len(probabilities)!=3 or not all(re.fullmatch(r'\d+(?:\.\d+)?%',x) for x in probabilities):raise ValueError('足彩概率格式异常')
                probs=[float(x[:-1]) for x in probabilities]
                if any(not math.isfinite(x) or not 0<=x<=100 for x in probs) or abs(sum(probs)-100)>.11:raise ValueError('足彩胜平负概率不符')
                code={'主胜':'3','平局':'1','客胜':'0'}.get(match['first'])
                if data['schema']==2:
                    if not code:raise ValueError('足彩首选无效')
                    continue
                if not 1<=len(choices)<=3 or len(set(choices))!=len(choices) or not set(choices)<={'3','1','0'} or code not in choices:
                    raise ValueError('足彩复式选择不包含正式首选')
                count*=len(choices)
            if data['schema']==2:continue
            if len(set(ids))!=14 or count!=issue['lines'] or count*2!=issue['cost'] or issue['cost']>150:
                raise ValueError('足彩复式注数、金额或比赛编号异常')
        elif any(m.get('choices') for m in matches) or 'cost' in issue or 'lines' in issue:
            raise ValueError('不完整足彩期次不得附投注方案')
    if len(set(numbers))!=len(numbers):raise ValueError('足彩期次重复')
    if data['state']=='complete' and any(i['state']!='complete' for i in issues):raise ValueError('足彩完成状态不一致')
    if data['state']=='closed' and any(i['state']!='closed' for i in issues):raise ValueError('足彩停售状态不一致')
    return data


def lottery_section(data,full=False):
    tracking=data.get('tracking',[])
    lines=['## 足彩开奖跟踪',*(safe(line) for line in tracking)] if tracking else []
    if data['state']=='no_issue':return '\n\n'.join(lines)
    lines.append('## 传统足彩14场胜负彩与任选9')
    if data['state']=='unavailable':lines.append('官方期次或赛前数据尚未核实。')
    for issue in data['issues']:
        lines.extend([f'### 第{issue["number"]}期 · 北京时间 {issue["closing"]} 停售',f'[官方期次公告]({issue["source"]})'])
        if issue.get('plans'):
            if issue.get('revisionNote'):lines.append(safe(issue['revisionNote']))
            lines.extend(plans.describe(issue['plans'],full,issue.get('merged')))
            if not full:lines.append(f"[打开两种方案的逐注明细]({VIEW}?day={data['date']}#lottery14)")
        elif issue['state']=='complete':
            lines.append(f'**均衡版 · {issue["lines"]}注 · 合计¥{issue["cost"]}**（3=主胜，1=平局，0=客胜；每期预算不超过150元）')
        elif issue['state']=='closed':lines.append('已停售，未生成新方案。')
        else:lines.append('赛前模型数据不完整，未生成整期复式方案。')
        for match in issue['matches']:
            name=f'{match["number"]:02d}. {safe(match["home"])}－{safe(match["away"])}'
            if 'probabilities' in match:
                name+=f'　{match["kickoff"][5:]}　胜/平/负 {" / ".join(match["probabilities"])}，首选 {match["first"]}'
                if match.get('choices'):name+='，复式 '+ '/'.join(match['choices'])
            else:name+='　赛前模型数据未核实'
            lines.append(name)
        lines.extend('数据提示：'+safe(note) for note in issue.get('notes',[]))
    lines.extend('数据提示：'+safe(note) for note in data.get('notes',[]))
    return '\n\n'.join(lines)


def lottery_files(day,folder):
    path=folder.parent/'14场胜负彩'/f'{day}.json'
    if not path.is_file():return {}
    data=validate_lottery(day,json.loads(path.read_text()))
    return {'lottery14.json':json.dumps(data,ensure_ascii=False,indent=2)+'\n'}


def append_lottery(day,files,source):
    manifest=validate_lottery(day,json.loads(source))
    meta=json.loads(files['status.json']);meta['lottery14']=manifest
    readme=files['README.md']
    if LOTTERY_BEGIN in readme:
        readme=readme.split(LOTTERY_BEGIN,1)[0].rstrip()+'\n'
    section=lottery_section(manifest,full=True)
    if section:readme+=f'\n{LOTTERY_BEGIN}\n{section}\n{LOTTERY_END}\n'
    return {**files,'status.json':json.dumps(meta,ensure_ascii=False,indent=2)+'\n','README.md':readme,'lottery14.json':source}


def validate_third(r):
    a,b,c=r["首选"],r["双重匹配Top30首选"],r["纯初赔首选"]
    group=GROUPS[len({a,b,c})-1] if a and b and c else "未齐"
    if group!=r["三模型对照"]:
        raise ValueError("三模型标记异常")
    if not c:
        if not r["纯初赔缺项"] or r["纯初赔次选"]:
            raise ValueError("未注明纯初赔缺项")
        return
    labels=("主胜","平局","客胜")
    counts=list(map(int,r["纯初赔30胜平负"].split("/")))
    ids=r["纯初赔30编号"].split("/")
    if (len(counts)!=3 or min(counts)<0 or sum(counts)!=30 or len(ids)!=30 or len(set(ids))!=30
        or r["比赛ID"] in ids or not all(i.isdecimal() for i in ids) or int(r["纯初赔库场数"])<30):
        raise ValueError("纯初赔匹配明细异常")
    i,j,_=sorted(range(3),key=lambda k:-counts[k])
    second=labels[j] if counts[i]-counts[j]<=3 and counts[j]>=9 else ""
    if c!=labels[i] or r["纯初赔次选"]!=second:
        raise ValueError("纯初赔方向与票数不一致")


def safe(s):
    return html.escape(" ".join(str(s).split())).translate(str.maketrans(
        {"|": "｜", "@": "＠", "[": "［", "]": "］", "*": "＊", "\x60": "｀", "\\": "＼"}))


BALANCED_PROBS = ("均衡版主胜概率","均衡版平局概率","均衡版客胜概率")

def validate(day, table, page, expected):
    from outputs.球探胜平负 import tiers
    import divergence45
    import swap45
    from t15_scope import LEAGUES
    records = list(csv.DictReader(io.StringIO(table.lstrip("\ufeff"))))
    if not records or len(records) != expected or len(records) != page.count("<details "):
        raise ValueError("HTML、CSV 与记录场次不一致")
    if day>=divergence45.START and not all(k in records[0] for k in divergence45.COLUMNS):
        raise ValueError("分歧45正式记录缺失")
    if len({int(r["比赛ID"]) for r in records}) != expected:
        raise ValueError("重复比赛")
    start = datetime.combine(day, datetime.min.time()).replace(hour=12)
    for r in records:
        units = None
        if day >= date(2026,12,21) and r.get("均衡版首选") not in ("主胜","平局","客胜"):
            raise ValueError("缺少均衡版正式首选")
        if day >= date(2026,12,21) or "均衡版首选" in r:
            probs=[r.get(k,"") for k in BALANCED_PROBS]
            if not all(re.fullmatch(r"[0-9]{1,3}\.[0-9]%",s) for s in probs):
                raise ValueError("缺少均衡版融合概率")
            units=[int(s[:-1].replace(".","")) for s in probs]
            labels=("主胜","平局","客胜")
            peak=r.get("均衡版概率最高项")
            if sum(units)!=1000 or peak not in labels or units[labels.index(peak)]!=max(units):
                raise ValueError("均衡版融合概率或最高项异常")
        if day >= date(2026,12,22) or "推荐等级" in r:
            level,action,reason = (r.get(k) for k in tiers.COLUMNS)
            if r.get("调换45版本"):
                swap45.verify(r)
                action,reason=r["调换45原建议"],r["调换45原说明"]
            if r.get("分歧45版本"):
                if (r["分歧45版本"]!=divergence45.VERSION or not divergence45.target_csv(r)
                        or r.get("分歧45状态") not in (divergence45.ACTIVE,"暂不推荐","配额待核")):
                    raise ValueError("分歧45适用范围异常")
                if r["分歧45状态"]==divergence45.ACTIVE:
                    if not divergence45.verify_action(r):
                        raise ValueError("分歧45推荐方向或证据异常")
                    action,reason=r["分歧45原建议"],r["分歧45原说明"]
                elif action!=r.get("分歧45原建议") or reason!=r.get("分歧45原说明"):
                    raise ValueError("未启用分歧45的建议被更改")
            elif divergence45.target_csv(r) and r.get("分歧45期后配额"):
                raise ValueError("分歧45目标未记录状态")
            if level in tiers.LEVELS[:2]:
                ok = ((action == r.get("均衡版首选") and reason in ("顺向单选","反向单选"))
                      or tiers.valid_display_pair(level, action, reason, r.get("均衡版首选"),
                                                  r.get("最低平均初赔项"), units))
            elif level == "风险提示":
                ok = ((action == "暂不推荐" and reason in ("无唯一低赔球队","首选落后超过10个百分点","未入选本批单选"))
                      or (action in ("主胜＋平局","平局＋客胜") and r.get("均衡版首选") in action.split("＋")
                          and reason in ("低赔方不胜概率至少65%","低赔方不胜概率至少63%（原普通推荐）",
                                         "低赔方不胜概率至少63%（原暂不推荐）")))
            else:
                ok = False
            if not ok:
                ok = (tiers.valid_coverage_pair(level, action, reason, r.get("均衡版首选"),
                                                r.get("最低平均初赔项"), units)
                      or tiers.valid_ordinary_single(level, action, reason, r.get("均衡版首选"),
                                                     r.get("最低平均初赔项"), units))
            if not ok or "分级建议" not in page:
                raise ValueError("均衡版分级不完整或与首选冲突")
        if day >= date(2026,12,18) and r.get("赛事编号") not in LEAGUES:
            raise ValueError("不在赛事白名单")
        at = datetime.fromisoformat(r["开赛时间(北京)"])
        pred = datetime.fromisoformat(r["预测时间(北京)"])
        price = datetime.fromisoformat(r["欧赔采集时间"]).astimezone(ZONE).replace(tzinfo=None)
        if not (start <= at < start + timedelta(days=1) and day <= pred.date()
                and price.replace(microsecond=0) <= pred < at):
            raise ValueError("赛前时点不符")
        if r["模型版本"] != expected_version(day) or r["赛果模型版本"] != expected_version(day) or int(r["欧赔家数"]) < 5:
            raise ValueError("模型版本或欧赔家数不符")
        if expected_version(day) == VERSION:
            if (r.get("冷门风险模型") != "33" or r.get("平局风险模型") != "31.3"
                    or r.get("冷门风险") not in ("是","否","不适用") or r.get("平局风险") not in ("是","否")
                    or not 0 <= float(r["31.3平局概率"].rstrip("%")) <= 100):
                raise ValueError("风险模型或提示缺失")
            if r["冷门风险"] != "不适用" and (r.get("冷门方向") not in ("主胜","客胜")
                    or not 0 <= float(r["33冷门概率"].rstrip("%")) <= 100):
                raise ValueError("冷门方向或概率异常")
        if "纯初赔首选" in r:
            validate_third(r)
        if "双重匹配Top30首选" in r:
            pick = r["双重匹配Top30首选"]
            if pick:
                flag = "一致" if pick==r["首选"] else "分歧"
                if (pick not in ("主胜","平局","客胜") or flag!=r["双模型对照"]
                    or len(set(r["模式Top30编号"].split("/")))!=30
                    or r["比赛ID"] in r["模式Top30编号"].split("/")
                    or not 0<=int(r["Top30强参考数"])<=30
                    or sum(map(int,r["Top30强参考胜平负"].split("/")))!=int(r["Top30强参考数"])):
                    raise ValueError("Top30 对照或匹配明细异常")
                if "Top30次选" in r:
                    second = r["Top30次选"]
                    labels = ("主胜","平局","客胜")
                    scores = list(map(float,r["Top30综合得分"].split("/")))
                    all30 = list(map(int,r["Top30全部胜平负"].split("/")))
                    if (len(scores)!=3 or not all(0<=x<=1 for x in scores)
                        or len(all30)!=3 or min(all30)<0 or sum(all30)!=30
                        or (second and (second==pick or second not in labels))
                        or r["Top30方向关系"]!=("一致" if flag=="一致" else "交叉一致" if second==r["首选"] else "完全分歧")):
                        raise ValueError("Top30 次选或评分异常")
            elif r["双模型对照"]!="未覆盖" or not r["五家缺项"]:
                raise ValueError("未注明第二模型缺失原因")
        if r["首选"] not in ("主胜", "平局", "客胜") or r["次选"] == r["首选"]:
            raise ValueError("首选或次选异常")
        chances = [float(r[k].removesuffix("%")) for k in ("主胜", "平局", "客胜")]
        if not all(0 <= x <= 100 for x in chances) or abs(sum(chances) - 100) > .01:
            raise ValueError("概率总和异常")
    divergence45.validate_batch(records)
    swap45.validate_batch(records)
    return records


def prepare(day, folder, total, source, notes=(), *, previous=()):
    from outputs.球探胜平负 import tiers
    end = day + timedelta(days=1)
    stem = folder / f"{day:%Y%m%d}-1200至{end:%Y%m%d}-1200前"
    files, rows = {}, []
    if total:
        for ext in ("csv", "html"):
            file = stem.with_suffix("." + ext)
            if file.is_symlink():
                raise ValueError("报告文件不应是链接")
            files["matches." + ext] = file.read_bytes().decode("utf-8")
        rows = validate(day, files["matches.csv"], files["matches.html"], total)
    else:
        files["empty.txt"] = "本次没有符合固定五家有效初赔条件的未开赛场次。\n"
    if any(re.search(r"/Users/|file://|github_pat_|gh[pousr]_[A-Za-z0-9]{20}|-----BEGIN .*PRIVATE KEY", s) for s in files.values()):
        raise ValueError("报告中发现本机信息或疑似凭据，停止上传")
    model = expected_version(day)
    dual = sum(bool(r["次选"]) for r in rows)
    status = {"date": str(day), "model": model, "source": source, "matches": total,
              "double": dual, "created": datetime.now(ZONE).isoformat(timespec="seconds")}
    scope = "固定五家初赔齐全（Bet365、立博、Interwetten、Pinnacle、William Hill）" if day.isoformat() >= "2026-12-21" else "有效欧赔至少 5 家"
    lines = [f"# 球探胜平负 · {source} · {day}", "",
             f"北京时间 {day} 12:00 至 {end} 12:00 前。模型 {model}，{scope}。",
             "", f"**{total} 场**，单选 {total-dual} 场，双选 {dual} 场。首选由模型决定，概率为原始输出。", ""]
    primary = bool(rows and "均衡版首选" in rows[0])
    if primary or day >= date(2026,12,21):
        status["primary_model"]="均衡版"
        lines[2] = f"北京时间 {day} 12:00 至 {end} 12:00 前。{scope}。"
        counts57 = "、".join(f"{k} {sum(r['均衡版首选']==k for r in rows)} 场" for k in ("主胜","平局","客胜"))
        lines[4] = f"**均衡版 正式首选 · {total} 场**　{counts57}。均衡版 融合概率依次为主胜、平局、客胜，◆ 表示首选与最高概率项不同。其余三模型仅供对照。"
    graded = bool(rows and "推荐等级" in rows[0])
    if graded:
        status["tiers"] = {k:sum(r["推荐等级"]==k for r in rows) for k in tiers.LEVELS}
        status["tier_double"] = sum("＋" in r["分级建议"] for r in rows)
        status["tier_double_by_level"] = {
            k:sum(r["推荐等级"]==k and "＋" in r["分级建议"] for r in rows) for k in tiers.LEVELS}
        lines += ["**"+tiers.summary([[r[k] for k in tiers.COLUMNS] for r in rows])+"**",
                  "双选单独统计命中，不计入首选命中，暂不推荐场次保留原首选供复盘。", ""]
    if rows:
        import divergence45
        special=divergence45.report_stats(rows)
        if special:
            status['divergence45']=special
            lines += [divergence45.report_line(special),"专项双选与均衡版正式首选分别统计。",""]
        import swap45
        swap=swap45.report_stats(rows)
        if swap:
            status["swap45"]=swap
            lines += [swap45.report_line(swap),""]
    if source in ("本机 ORCA", "云端补跑"):
        lines += [f"[打开交互推荐看板]({VIEW}?day={day})", ""]
    report_notes = list(notes)
    if total:
        context = re.search(r'<script id="dashboard-context" type="application/json">([^<>]+)</script>',
                            files["matches.html"])
        if context:
            view = json.loads(context[1])
            if view.get("mode") != "local" or view.get("count") != total:
                raise ValueError("交互报告场数或类型不符")
            if not isinstance(view.get("issues"), list) or not all(isinstance(s, str) for s in view["issues"]):
                raise ValueError("交互报告批次提示异常")
            report_notes.extend(view["issues"])
    status["notes"] = list(dict.fromkeys(report_notes))
    if model == VERSION:
        status.update(upset_model="33", draw_model="31.3", opportunity_model="15.2")
        lines += [f"**33 冷门风险 {sum(r['冷门风险']=='是' for r in rows)} 场，31.3 平局风险 {sum(r['平局风险']=='是' for r in rows)} 场。** "
                  "两项可同时提示，不改变首选、次选。模拟方向沿用 15.2。", ""]
    top30 = bool(rows and "双重匹配Top30首选" in rows[0])
    second_name = "双重匹配Top30" if top30 else "五家PRO"
    duo = bool(rows and second_name+"首选" in rows[0])
    triple = top30 and "纯初赔首选" in rows[0]
    if triple:
        counts=[sum(r["三模型对照"]==k for r in rows) for k in GROUPS]
        status.update(third="纯初赔",groups=dict(zip(GROUPS,counts)),dualPure=sum(bool(r["纯初赔次选"]) for r in rows))
        lines += ["**★ "+"，".join(f"{k} {n} 场" for k,n in zip(GROUPS,counts))+"**",
                  f"纯初赔动态双选 {status['dualPure']} 场。只比较三个首选，次选不参与一致判断。", ""]
    if duo:
        flags = [r["双模型对照"] for r in rows]
        status.update(parallel=second_name,agree=flags.count("一致"),split=flags.count("分歧"),missing=flags.count("未覆盖"))
        lines += [f"**29.3 与{second_name}**　首选一致 {status['agree']} 场，分歧 {status['split']} 场，未覆盖 {status['missing']} 场。",
                  "29.3 次选及风险提示沿用原模型。历史Top5为相似比赛的主胜/平局/客胜场数，由你选择采用哪一项。", ""]
    dynamic = top30 and "Top30次选" in rows[0]
    if dynamic:
        status.update(dual30=sum(bool(r["Top30次选"]) for r in rows),
                      cross30=sum(r["Top30方向关系"]=="交叉一致" for r in rows))
        lines += [f"Top30 动态双选 {status['dual30']} 场。首选分歧中，29.3 首选与 Top30 次选交叉一致 {status['cross30']} 场。得分按胜平负排列，不是概率。", ""]
    if total:
        previous = re.findall(r'<p class="previous-noon">([^<>]+)</p>', files["matches.html"])
    if previous:
        if not previous[0].startswith(f"昨日正式午报 · {day-timedelta(days=1)} "):
            raise ValueError("昨日午报日期不符")
        status["previous_noon"] = [safe(line) for line in previous]
        lines[2:2] = ["**"+status["previous_noon"][0]+"**","",*status["previous_noon"][1:],"","**今日预测**",""]
    files["status.json"] = json.dumps(status, ensure_ascii=False, indent=2) + "\n"
    for note in status["notes"]:
        lines.extend([safe(note), ""])
    if source != "本机 ORCA":
        lines.extend(["本次仅覆盖运行时还未开球的比赛。未在午间采集的报价无法用于午间机会模拟。", ""])
    if rows:
        columns = ["北京时间","赛事","主队","客队","首选","次选"]
        if model == VERSION:
            columns += ["33 冷门风险","31.3 平局风险"]
        columns += ["主胜","平局","客胜","欧赔家数","模拟方向"]
        if duo:
            columns[4:6] = ["29.3首选",second_name+"首选","对照","历史Top5胜/平/负","29.3次选"]
        if top30:
            lines += ["**★ 一致场次优先**，各组按开球时间排列。Top30 中至少四项模式相同的比赛参与投票。", ""]
            columns.insert(8,"强参考胜/平/负")
            if dynamic:
                columns[7:7] = ["Top30次选","综合得分胜/平/负","全部30胜/平/负"]
            if triple:
                columns[6:7]=["纯初赔首选","三模型对照","纯初赔次选","纯初赔30胜/平/负","前两模型"]
                rows=sorted(rows,key=lambda r:(GROUPS.index(r["三模型对照"]),r["开赛时间(北京)"]))
            else:
                rows = sorted(rows,key=lambda r:(r["双模型对照"]!="一致",r["开赛时间(北京)"]))
        if primary:
            columns[4:4]=["均衡版正式首选",*BALANCED_PROBS]
        if graded:
            columns[4:4]=tiers.COLUMNS
            rows=sorted(rows,key=lambda r:(tiers.ORDER[r["推荐等级"]],r["开赛时间(北京)"]))
        lines.extend(["|"+"|".join(columns)+"|", "|"+"---|"*len(columns)])
        for r in rows:
            fields = [r["开赛时间(北京)"][5:], r["赛事"], r["主队"], r["客队"], r["首选"],
                      r["次选"] or "—", r["主胜"], r["平局"], r["客胜"], r["欧赔家数"], r["模拟方向"] or "—"]
            if model == VERSION:
                cold = r["冷门方向"]+" "+r["33冷门概率"] if r["冷门风险"]=="是" else ("不适用" if r["冷门风险"]=="不适用" else "—")
                fields[6:6] = [cold, r["31.3平局概率"] if r["平局风险"]=="是" else "—"]
            if duo:
                fields[5:5] = [r[second_name+"首选"] or ("未覆盖 "+r["五家缺项"]),r["双模型对照"],r["历史Top5胜平负"] or "—"]
                if top30:
                    fields.insert(8,r["Top30强参考胜平负"] or "—")
                    if dynamic:
                        fields[7:7] = [r[k] or "—" for k in ("Top30次选","Top30综合得分","Top30全部胜平负")]
                        fields[6] = r["Top30方向关系"] or fields[6]
                    if triple:
                        tag=r["三模型对照"]
                        fields[6:7]=[r["纯初赔首选"] or "未覆盖", "★ 三方一致" if tag=="三方一致" else tag,
                                     r["纯初赔次选"] or "—",r["纯初赔30胜平负"] or "—",fields[6]]
                    elif fields[6]=="一致":
                        fields[6]="★ 一致"
            fields = list(map(safe,fields))
            if triple and r["三模型对照"]=="三方一致":
                fields[7]="**★ 三方一致**"
            if primary:
                mark=" ◆" if r["均衡版首选"]!=r["均衡版概率最高项"] else ""
                fields[4:4]=["**推荐 "+r["均衡版首选"]+mark+"**",*[r[k] for k in BALANCED_PROBS]]
            if graded:
                fields[4]="**首选 "+r["均衡版首选"]+mark+"**"
                fields[4:4]=["**"+r["推荐等级"]+"**",r["分级建议"],r["筛选说明"]]
            lines.append("|" + "|".join(fields) + "|")
    else:
        lines.append(files["empty.txt"])
    files["README.md"] = "\n".join(lines) + "\n"
    lottery=lottery_files(day,folder)
    if lottery:files=append_lottery(day,files,lottery['lottery14.json'])
    return files


def blob_id(s):
    data = s.encode()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def read_blob(sha):
    obj=api('/git/blobs/'+sha)
    if obj.get('encoding')!='base64':raise ValueError('远端文件编码异常')
    text=base64.b64decode(obj['content']).decode('utf-8')
    if blob_id(text)!=sha:raise ValueError('远端文件散列不符')
    return text


def lottery_state(day,files):
    if 'lottery14.json' not in files:return None
    data=validate_lottery(day,json.loads(read_blob(files['lottery14.json'])))
    return data['state']


def register_plans(base, payload, day, source):
    data=validate_lottery(day,json.loads(source))
    if not any(issue.get('plans') for issue in data['issues']):return
    previous=tree(base).get(plans.LEDGER)
    ledger=json.loads(read_blob(previous)) if previous else {}
    for issue in data['issues']:
        games=issue.get('plans',{})
        if not games:continue
        number=issue['number']
        if number in ledger:
            old=ledger[number]
            frozen=json.loads(read_blob(old['snapshot']))
            prior=next(i for i in frozen['issues'] if i['number']==number)
            if any(games.get(k)!=v for k,v in prior['plans'].items()):
                raise ValueError('已封存方案不可替换')
            if set(games)==set(old['games']):continue
        if datetime.now(ZONE).replace(tzinfo=None)>=datetime.fromisoformat(issue['closing']):
            raise ValueError('已停售，跳过新增方案')
        ledger[number]=dict(number=number,day=str(day),drawing=issue['drawing'],games=list(games),
                            snapshot=blob_id(source),generated=data['generated'])
    payload[plans.LEDGER]=json.dumps(ledger,ensure_ascii=False,indent=2)+'\n'


def publish(day, files, trial=False, *, upgrade=False):
    key = ("trial-" if trial else "") + str(day)
    for attempt in range(3):
        try:
            head, base, existing = state(key)
            if present(existing):
                prior_lottery=lottery_state(day,existing) if 'lottery14.json' in files else None
                if upgrade:
                    prior=json.loads(read_blob(existing['lottery14.json']))
                    revised=json.loads(files['lottery14.json'])
                    if prior['schema']!=1 or revised['schema']!=2 or prior['state']!='complete':
                        raise ValueError('仅允许停售前从旧版升级一次')
                    def identities(data):
                        return [(x['number'],x['closing'],[{k:v for k,v in m.items() if k!='choices'} for m in x['matches']]) for x in data['issues']]
                    if identities(prior)!=identities(revised):raise ValueError('原始预测不一致')
                elif 'lottery14.json' not in files or prior_lottery in LOTTERY_FINAL:
                    print("已归档，保留首次成功结果", key)
                    return
                new_lottery=validate_lottery(day,json.loads(files['lottery14.json']))
                if prior_lottery=='incomplete':
                    previous=json.loads(read_blob(existing['lottery14.json']))
                    current={item['number']:item for item in new_lottery['issues']}
                    for frozen in previous['issues']:
                        if not frozen.get('plans'):continue
                        updated=current.get(frozen['number'])
                        if not updated or updated['closing']!=frozen['closing']:
                            print('保留已归档有效方案',key)
                            return
                        identity=lambda item:[(m['day'],m['home'],m['away']) for m in item['matches']]
                        if identity(updated)!=identity(frozen):
                            print('原期次对阵有变，保留封存记录待核',key)
                            return
                        if updated['state']!='complete' or frozen['state']=='complete':
                            updated.clear()
                            updated.update(frozen)
                        else:
                            updated['plans'].update(frozen['plans'])
                            if 'merged' in updated:
                                for game, plan in frozen['plans'].items():
                                    updated['merged'][game]=frozen.get('merged',{}).get(game) or plans.merge_tickets(plan)
                            updated['notes'].append('任选9沿用首次发布的场号及75注，14场由后续补齐的概率生成。')
                    files['lottery14.json']=json.dumps(new_lottery,ensure_ascii=False,indent=2)+'\n'
                if prior_lottery=='incomplete' and new_lottery['state']=='unavailable':
                    print('保留已有足彩缺项结果',key);return
                # Supplement only the official report's metadata and summary. The
                # original normal match CSV/HTML and their content hashes stay intact.
                original={name:read_blob(existing[name]) for name in ('status.json','README.md')}
                files=append_lottery(day,original,files['lottery14.json'])
                if upgrade:files['lottery14-v1.json']=read_blob(existing['lottery14.json'])
            elif not present(files):
                raise RuntimeError('常规午报尚未归档，不能单独附加足彩结果')
            if day != today():
                raise RuntimeError("已跨日，拒绝写入过期午报")
            payload = {key + "/" + k: v for k, v in files.items()}
            if not trial and 'lottery14.json' in files:
                register_plans(base,payload,day,files['lottery14.json'])
            if not trial or "README.md" not in tree(base):
                payload["README.md"] = f"[打开 {key} 报告目录]({LINK}/{key})\n\n" + files["README.md"]
            entries = [dict(path=k, mode="100644", type="blob", content=v) for k,v in payload.items()]
            new = api("/git/trees", "POST", {"base_tree": base, "tree": entries})["sha"]
            root = tree(new)
            if plans.LEDGER in payload and root.get(plans.LEDGER)!=blob_id(payload[plans.LEDGER]):
                raise RuntimeError('开奖登记与待归档文件不符')
            saved = tree(root[key])
            if any(saved.get(k) != blob_id(v) for k,v in files.items()):
                raise RuntimeError("远端内容与待归档文件不符")
            c = api("/git/commits", "POST", {"message": "球探 " + VERSION + " " + key, "parents":[head], "tree":new})
            updated = api("/git/refs/heads/reports", "PATCH", {"sha": c["sha"], "force":False})
            if updated["object"]["sha"] != c["sha"]:
                raise RuntimeError("远端更新未确认")
            print("已核对远端文件", key, len(files))
            return
        except (RuntimeError, subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def check():
    now = datetime.now(ZONE)
    if now.hour < 12 or (os.environ["GITHUB_EVENT_NAME"] == "schedule" and now.hour == 12 and now.minute < 17):
        raise RuntimeError("仍在本机优先时段，停止补跑")
    trial = os.environ.get("TRIAL") == "true"
    key = ("trial-" if trial else "") + str(now.date())
    lottery_enabled=now.date()>=LOTTERY_START
    for i in range(3):
        try:
            existing=state(key)[2];normal_done=present(existing)
            done=normal_done and (not lottery_enabled or lottery_state(now.date(),existing) in LOTTERY_FINAL)
            break
        except (RuntimeError, subprocess.TimeoutExpired):
            if i == 2:
                raise
            time.sleep(5)
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        print(f"run={'false' if done else 'true'}",file=out)
        print("day=" + str(now.date()),file=out)
        if lottery_enabled:print(f"lottery_only={'true' if normal_done and not done else 'false'}",file=out)
    if done:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            print(f"[{key} 已有核验通过的午报]({LINK}/{key})，本次跳过云端预测。",file=out)
        print("已有常规午报及足彩期次确认，跳过云端预测。")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    elif sys.argv[1] == "save":
        day = date.fromisoformat(os.environ["REPORT_DAY"])
        dest = Path("bundle")
        files = {p.name: p.read_bytes().decode() for p in dest.iterdir()
                 if p.is_file() and not p.is_symlink() and p.name in
                 ("matches.csv", "matches.html", "README.md", "status.json", "empty.txt", "lottery14.json")}
        if 'lottery14.json' in files:validate_lottery(day,json.loads(files['lottery14.json']))
        if set(files)!={'lottery14.json'}:
            meta = json.loads(files["status.json"])
            if not present(files) or meta["date"] != str(day) or meta["model"] != VERSION:
                raise ValueError("报告日期或版本不符")
            if meta["matches"]:
                validate(day, files["matches.csv"], files["matches.html"], meta["matches"])
        publish(day, files, os.environ.get("TRIAL") == "true")
