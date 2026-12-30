"""独立于午报的临场观察。只读 reports，只向 t15 写首次赛前快照。"""
import base64
import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median

import archive
import t15_scope
sys.path.insert(0, str(Path(__file__).resolve().parent / 'outputs/球探胜平负'))
import titan

PICKS = ('主胜', '平局', '客胜')
M = timedelta(minutes=1)
BRANCH = 't15'
VERSION = 't15.1'


def reviewable(v):
    return t15_scope.in_scope(v) and len(v.get('opening',{})) >= 5


def now():
    return datetime.now(titan.ZONE).replace(microsecond=0)


def bj(s):
    return datetime.fromisoformat(s).replace(tzinfo=titan.ZONE)


def valid(q):
    return len(q) == 3 and all(1 < x <= 1000 for x in q) and .93 <= sum(1/x for x in q) <= 1.4


def prob(q):
    total = sum(1/x for x in q)
    return [100/x/total for x in q]


def schedule(day, *, include_pattern=False):
    obj = archive.api('/contents/' + day + '/matches.csv?ref=reports')
    if obj.get('encoding') == 'none':  # GitHub Contents API omits files over 1 MiB
        obj = archive.api('/git/blobs/'+obj['sha'])
    data = base64.b64decode(obj['content']).decode()
    if archive.blob_id(data) != obj['sha']:
        raise ValueError('午报校验失败')
    rows = {}
    for r in csv.DictReader(io.StringIO(data.lstrip('\ufeff'))):
        sid, at = r['比赛ID'], r['开赛时间(北京)']
        stop = min(bj(r['预测时间(北京)']), datetime.fromisoformat(r['欧赔采集时间']))
        if (not re.fullmatch(r'[0-9]{4,10}', sid) or sid in rows or r['模型版本'] != '29.3'
                or r['首选'] not in PICKS or int(r['欧赔家数']) < 5
                or not bj(day+' 12:00') <= bj(at) < bj(day+' 12:00')+timedelta(days=1)
                or not stop <= bj(r['预测时间(北京)']) < min(now(), bj(at))):
            continue
        lg = t15_scope.TRANSITION.get(sid) if day=='2026-12-17' else r.get('赛事编号')
        if lg not in t15_scope.LEAGUES:
            continue
        opening = {}
        for code, name in titan.EU.items():
            stamp = r.get(name+'·最早明细时间')
            if stamp and bj(stamp) < bj(day+' 12:00') and bj(stamp) <= stop:
                q = [float(r[name+'·'+i]) for i in '胜平负']
                if valid(q):
                    opening[code] = q
        if len(opening) >= 5:
            rows[sid] = dict(sid=int(sid), at=at, lg=lg, league=r['赛事'], home=r['主队'], away=r['客队'],
                             pick=r['首选'], opening=opening, report=obj['sha'], day=day)
            if include_pattern and r.get('分歧45状态')=='已应用':
                import divergence45
                special=divergence45.metadata(r)
                if special:rows[sid]['divergence45']=special
            if include_pattern and r.get('调换45状态')=='已调换':
                import swap45
                special=swap45.metadata(r)
                if special:rows[sid]['swap45']=special
            if include_pattern and r.get('六项差值模式'):
                value = r['六项差值模式']
                if not re.fullmatch(r"\d{1,3}-\d{1,3}(/\d{1,3}-\d{1,3}){5}",value):
                    raise ValueError("差值模式格式异常")
                rows[sid]['pattern'] = [list(map(int,s.split('-'))) for s in value.split('/')]
    return rows


def parse(raw, r, seen):
    if titan.eu_open(raw, r)['listed_time'] != r['at'] or seen >= bj(r['at']):
        raise ValueError('改期或已开赛')
    text = raw.decode('utf-8-sig', 'replace')
    def lines(name):
        match = re.search(r'\bvar '+name+r'\s*=\s*(?:new )?Array\((.*?)\);', text)
        return re.findall(r'"([^"]+)"', match[1]) if match else []
    books, details = defaultdict(list), defaultdict(list)
    for record in lines('game'):
        fields = record.split('|')
        if len(fields) >= 13:
            books[fields[0]].append(fields)
    for item in lines('gameDetail'):
        key, _, data = item.partition('^')
        details[key].append(data)
    fresh, prior = {}, {}
    cutoff = bj(r['at']) - 30*M
    for k, initial in r['opening'].items():
        if len(books[k]) != 1:
            continue
        row = books[k][0]
        if len(details[row[1]]) != 1:
            continue
        try:
            if list(map(float, row[3:6])) != initial:
                continue
            ticks = {}
            for tick in details[row[1]][0].rstrip(';').split(';'):
                f = tick.split('|')
                t, q = bj(f[7]+'-'+f[3]), list(map(float, f[:3]))
                if len(f) != 8 or not valid(q) or t > seen:
                    raise ValueError
                ticks[t] = q if ticks.get(t, q) == q else None
            last = max(ticks)
            if seen-last > 90*M or ticks[last] != list(map(float, row[10:13])):
                continue
            fresh[k] = ticks[last]+[last.isoformat()]
            early = max((t for t in ticks if t < cutoff), default=None)
            if early and cutoff-early <= 90*M and ticks[early]:
                prior[k] = ticks[early]
        except (ValueError, IndexError):
            continue
    return fresh, prior


def detect(opening, fresh, prior, pick, first=None):
    flags = []
    i = PICKS.index(pick)
    comparisons = [('初盘', opening, 5.0), ('开赛前30分钟', prior, 2.5)]
    if first:
        comparisons.append(('首轮临场', {k:q[:3] for k,q in first['fresh'].items()}, 2.5))
    for label, base, threshold in comparisons:
        keys = sorted(base.keys() & fresh.keys())
        if len(keys) < 3:
            continue
        start = [prob(base[k]) for k in keys]
        end = [prob(fresh[k][:3]) for k in keys]
        a, b = [[median(col) for col in zip(*z)] for z in (start, end)]
        delta = [[y-x for x,y in zip(u,v)] for u,v in zip(start,end)]
        movement = [median(col) for col in zip(*delta)]
        def add(reason, j, sign, limit):
            n = sum(sign*d[j] >= limit/2 for d in delta)
            if sign*movement[j] >= limit and n >= 3 and n*3 >= len(keys)*2:
                flags.append(dict(reason=reason, base=label, side=PICKS[j], pp=round(movement[j],2),
                                  agree=n, total=len(keys)))
        add('首选转弱', i, -1, threshold)
        add('平局升温', 1, 1, threshold*.7)
        j, h = max(range(3), key=a.__getitem__), max(range(3), key=b.__getitem__)
        if j != h and a[j]-a[h] >= 1 and b[h]-b[j] >= 1:
            add('热门易位', h, 1, min(threshold, 2.5))
        strongest = max(range(3), key=movement.__getitem__)
        if strongest != 1:
            add('多家公司同向', strongest, 1, threshold)
    return flags


def identity(r, s):
    return all(r[k] == s[k] for k in ('sid','home','away','at','league'))


def fixtures(at, finished=False):
    days = {(at-timedelta(hours=10)).date()}
    if at.hour in (9,10):
        days.update([at.date(), at.date()-timedelta(days=1)])
    index = defaultdict(list)
    for day in sorted(days):
        for s in titan.calendar(day, finished, tries=2):
            index[s['sid']].append(s)
    return index


def capture(r, first=None):
    raw = titan.get(titan.EU_URL.format(r['sid']), tries=2)
    seen = now()
    if not 5*M <= bj(r['at'])-seen <= 17*M:
        raise ValueError('超出临场窗口')
    fresh, prior = parse(raw, r, seen)
    flags = detect(r['opening'], fresh, prior, r['pick'], first)
    key = hashlib.sha256(raw + seen.isoformat().encode()).hexdigest()[:10]
    out = dict(r, rule=VERSION, key=key, seen=seen.isoformat(), fresh=fresh, prior=prior,
               flags=flags, status='异常' if flags else '正常' if len(fresh)>=3 else '新报价不足')
    if first:
        out['first'] = first
    return out


def can_extend(first, clock):
    return (not first['flags'] and 'first' not in first
            and datetime.fromisoformat(first['seen'])+3*M <= clock <= bj(first['at'])-5*M)


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',',':'))+'\n'


def state(day):
    head = archive.api('/git/ref/heads/'+BRANCH)['object']['sha']
    base = archive.api('/git/commits/'+head)['tree']['sha']
    sha = archive.tree(base).get(day+'.json')
    old = {}
    if sha:
        body = base64.b64decode(archive.api('/git/blobs/'+sha)['content']).decode()
        if archive.blob_id(body) != sha:
            raise ValueError('临场记录校验失败')
        old = json.loads(body)
    return head, base, old


def publish(day, batch):
    for attempt in range(3):
        head, base, old = state(day)
        updates = {k:v for k,v in batch.items() if bj(v['at']) > now()+3*M and
                   (k not in old or (old[k]==v.get('first') and can_extend(old[k],datetime.fromisoformat(v['seen']))))}
        if not updates:
            return
        old.update(updates)
        alerts = [dict(lg=v.get('lg') or t15_scope.TRANSITION.get(str(v['sid'])), books=len(v['opening']), **{k:v[k] for k in ('sid','key','at','league','home','away','pick','flags','seen')})
                  for v in old.values() if v['flags'] and bj(v['at'])>now() and reviewable(v)]
        files = {day+'.json':encode(old), 'alerts.json':encode(alerts)}
        tree = [dict(path=k, mode='100644', type='blob', content=v) for k,v in files.items()]
        root = archive.api('/git/trees','POST',dict(base_tree=base, tree=tree))['sha']
        commit = archive.api('/git/commits','POST',dict(message='临场观察 '+now().isoformat(),
                                                      tree=root,parents=[head]))
        if any(datetime.fromisoformat(commit['committer']['date']) >= bj(v['at']) for v in updates.values()):
            raise ValueError('封存迟到')
        try:
            archive.api('/git/refs/heads/'+BRANCH,'PATCH',dict(sha=commit['sha'],force=False))
            print('新增封存',len(updates),'异常',sum(bool(v['flags']) for v in updates.values()),flush=True)
            return
        except RuntimeError:
            if attempt == 2:
                raise
            time.sleep(2)


def plan(rows,start,horizon):
    groups = defaultdict(dict)
    more = False
    for sid,r in rows.items():
        at = bj(r['at'])
        if at-start < 5*M:
            continue
        for lead in (16,8):
            due = at-lead*M
            if due <= start+horizon:
                groups[(due,at,lead)][sid] = r
            else:
                more = True
    return groups,more


def run(probe=False, window=False):
    start = now()
    day = str((start-timedelta(hours=12)).date())
    if window and os.getenv('REPORT_KEY') and os.environ['REPORT_KEY']!=day:
        print('午报日已变化，不串用上日任务')
        return
    try:
        rows = schedule(day)
    except RuntimeError as err:
        if not str(err).endswith('404'):
            raise
        print('未取得本日午报，跳过',day)
        return
    if probe:
        sample = [r for r in rows.values() if bj(r['at']) > now()+M][:3]
        for r in sample:
            f,p = parse(titan.get(titan.EU_URL.format(r['sid'])), r, now())
            print('只读连通性验证',r['sid'],len(f),len(p))
        return
    horizon = (260 if window else 26)*M
    groups,more = plan(rows,start,horizon)
    print('午报日',day,'合格午报',len(rows),'临场时段',len(groups),'还有后续',more,flush=True)
    if window and more:
        with open(os.environ['GITHUB_OUTPUT'],'a') as out:
            print('next_day='+day,file=out)
    def safe(item):
        r,first = item
        try:
            return capture(r,first)
        except (ValueError,OSError) as e:
            print('采集失败',r['sid'],str(e)[:80])
            return None
    failed = []
    for (due,at,lead),games in sorted(groups.items()):
        print('计划采集',due.isoformat(),len(games),'场',flush=True)
        time.sleep(max(0,(due-now()).total_seconds()))
        if at-now()<5*M:
            continue
        try:
            old = state(day)[2]
        except (RuntimeError,subprocess.TimeoutExpired) as err:
            print('读取封存异常',type(err).__name__)
            failed.append(at.isoformat())
            continue
        todo = [r for sid,r in games.items() if sid not in old or
                (lead==8 and can_extend(old[sid],now()) and old[sid]['report']==r['report'])]
        if not todo:
            continue
        try:
            live = fixtures(at)
        except ValueError:
            failed.append(at.isoformat())
            continue
        confirmed = [r for r in todo if live[r['sid']] and all(
            identity(r,s) and not s.get('status') for s in live[r['sid']])]
        print('待采',len(todo),'赛程确认',len(confirmed),flush=True)
        with ThreadPoolExecutor(4) as pool:
            requests = [(r,old.get(str(r['sid']))) for r in confirmed]
            batch = {str(v['sid']):v for v in pool.map(safe,requests) if v}
        if batch:
            try:
                publish(day,batch)
            except (RuntimeError,subprocess.TimeoutExpired,ValueError) as err:
                print('封存异常',type(err).__name__)
                failed.append(at.isoformat())
        if len(batch) < len(confirmed) or not confirmed:
            failed.append(at.isoformat())
    if window and more:
        time.sleep(max(0,(start+horizon-2*M-now()).total_seconds()))
    if failed:
        raise RuntimeError('临场数据缺口 '+str(failed))


if __name__ == '__main__':
    archive.verify_repo(archive.api())
    run('--probe' in sys.argv,'--window' in sys.argv)
