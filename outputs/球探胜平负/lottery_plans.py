"""Shared contracts for the two alternative 75-line plans and their public results."""
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
from itertools import combinations, product
import json
import math
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

GAMES = {'sfc': ('14场胜负彩', 14), 'nine': ('任选9', 9)}
CODES = '310'
LINES = 75
LEDGER = 'lottery-results.json'
PUBLIC = 'https://raw.githubusercontent.com/huanglu1987/titan007-bot-152/reports/'


def choose_nine(prob):
    """Jointly choose nine fixtures and coverage sizes, then keep just the fixture set."""
    import numpy as np
    ranked = np.argsort(-prob, axis=1, kind='stable')
    masses = np.take_along_axis(prob, ranked, axis=1).cumsum(1)
    states = {(0, 1): (0., ())}
    for j, row in enumerate(masses):
        updated = {}
        for (k, cost), (score, selected) in states.items():
            if k + len(prob) - j - 1 >= 9 and ((k, cost) not in updated or score > updated[k, cost][0]):
                updated[k, cost] = score, selected
            if k == 9:
                continue
            for size, mass in enumerate(row, 1):
                key = k + 1, cost * size
                if key[1] > LINES or mass <= 0:
                    continue
                value = score + math.log(mass)
                if key not in updated or value > updated[key][0]:
                    updated[key] = value, selected + (j,)
        states = updated
    return max(states.items(), key=lambda item: (item[1][0], -item[0][1]))[1][1]


def selected_games(entries):
    import numpy as np
    if len(entries) < 9:
        return
    numbers = [e['fixture']['number'] for e in entries]
    q = np.asarray([e['model']['tierInput'][1:] for e in entries], dtype=float)
    if q.shape != (len(entries), 3) or not np.isfinite(q).all() or (q < 0).any() or not np.allclose(q.sum(1), 1, atol=1e-6):
        raise ValueError('足彩概率异常')
    q = q / q.sum(1, keepdims=True)
    for game, (_, n) in GAMES.items():
        if len(entries) < n:
            continue
        chosen = range(14) if n == 14 else choose_nine(q)
        yield game, [numbers[j] for j in chosen], q[list(chosen)]


def make_plans(entries):
    """Original unconstrained Top 75 for historical comparisons."""
    plans = {}
    for game, slots, selected in selected_games(entries):
        # Extending any discarded prefix cannot outrank all 75 better prefixes
        # when extended by the same suffix. Stable ties use 3,1,0 order.
        prefixes = [(1., '')]
        for row in selected:
            extended = [(p * v, line + code) for p, line in prefixes for code, v in zip(CODES, row)]
            prefixes = sorted(extended, key=lambda pair: -pair[0])[:LINES]
        plans[game] = dict(numbers=slots, tickets=[s for _, s in prefixes],
                           cost=2 * LINES, lines=LINES)
    return plans


FIVE = 'five-v1'


def five_plans(entries):
    """Run the backtested five-slip partition on unrounded prematch probabilities."""
    import numpy as np
    jobs = []
    for game, slots, q in selected_games(entries):
        order = np.argsort(-q, axis=1, kind='stable')
        # Zero is the DP sentinel for an unreachable allocation.
        ranked = np.maximum(np.take_along_axis(q, order, axis=1), 1e-18)
        jobs.append((game, slots, order, ranked))
    if not jobs:
        return {}, {}
    payload = ''.join(str(len(slots))+' '+' '.join(map(str, q.ravel().tolist()))+'\n'
                      for _, slots, _, q in jobs)
    with TemporaryDirectory(prefix='lottery-five-') as tmp:
        binary = Path(tmp)/'solver'
        source = Path(__file__).with_name('lottery_five.cpp')
        subprocess.run(['/usr/bin/c++', '-std=c++17', '-O3', '-ffp-contract=off', str(source),
                        '-o', str(binary)], check=True, timeout=60)
        output = subprocess.run([str(binary)], input=payload, capture_output=True, text=True,
                                check=True, timeout=60).stdout.splitlines()
    plans, merged = {}, {}
    for (game, slots, order, q), line in zip(jobs, output, strict=True):
        fields = line.split()
        if len(fields) != 16:
            raise ValueError('五张复式求解输出不完整')
        rows, mass = [], 0.
        for i in range(1, 16, 3):
            count, offsets, widths = fields[i:i+3]
            cells, factors = [], []
            for j, a, b in zip(range(len(slots)), offsets, reversed(widths), strict=True):
                lo, hi = int(a), int(a)+int(b)
                if not 0 <= lo < hi <= 3:
                    raise ValueError('复式选择超出胜平负范围')
                cells.append(''.join(CODES[k] for k in sorted(order[j, lo:hi])))
                factors.append(sum(q[j, lo:hi]))
            rows.append(dict(row=cells, count=int(count)))
            mass += math.prod(factors)
        if not math.isclose(mass, float(fields[0]), rel_tol=1e-9):
            raise ValueError('五张复式的概率核验失败')
        rows.sort(key=lambda item: -item['count'])
        tickets = [''.join(t) for item in rows for t in product(*item['row'])]
        plan = dict(numbers=slots, tickets=tickets, lines=LINES, cost=2*LINES, format=FIVE)
        verify_merged(plan, rows)
        plans[game], merged[game] = plan, rows
    return plans, merged


def validate_plans(issue, generated):
    valid = [m for m in issue['matches'] if 'sid' in m]
    numbers = {m['number'] for m in valid}
    expected = {k for k, (_, n) in GAMES.items() if len(valid) >= n}
    plans = issue['plans']
    if (set(plans) != expected or len({m['sid'] for m in valid}) != len(valid)
            or (issue['state'] == 'complete') != (len(valid) == 14)
            or (issue['state'] == 'closed' and valid)):
        raise ValueError('足彩有效场数或方案不符')
    if any('choices' in m for m in issue['matches']) or 'cost' in issue or 'lines' in issue:
        raise ValueError('新旧方案混用')
    if plans and generated >= datetime.fromisoformat(issue['closing']):
        raise ValueError('足彩方案生成晚于停售')
    for game, plan in plans.items():
        n = GAMES[game][1]
        slots, tickets = plan['numbers'], plan['tickets']
        if (len(slots) != n or sorted(set(slots)) != slots or not set(slots) <= numbers
                or plan['lines'] != LINES or plan['cost'] != 150 or len(tickets) != LINES
                or len(set(tickets)) != LINES or any(not re.fullmatch('[310]{%d}' % n, line) for line in tickets)):
            raise ValueError('足彩场号、金额或75注组合异常')

        if 'format' in plan and (plan['format'] != FIVE or game not in issue.get('merged', {})):
            raise ValueError('缺少五张复式或方案版本错误')
    if 'merged' in issue:
        if set(issue['merged']) != set(plans):
            raise ValueError('合并表与玩法不符')
        for game, plan in plans.items():
            verify_merged(plan, issue['merged'][game])


def verify_merged(plan, rows):
    if plan.get('format') == FIVE and (len(rows) != 5 or any(item['count'] < 2 for item in rows)):
        raise ValueError('每套须恰好五张且每张均为复式')
    expanded = Counter()
    for item in rows:
        cells = item['row']
        if len(cells) != len(plan['numbers']) or any(c not in ('3','1','0','31','30','10','310') for c in cells):
            raise ValueError('复式选项或场号数量异常')
        count = math.prod(map(len, cells))
        if type(item['count']) is not int or count != item['count'] or expanded.total() + count > LINES:
            raise ValueError('复式注数错误')
        expanded.update(map(''.join, product(*cells)))
    if (expanded != Counter(plan['tickets']) or len(expanded) != LINES
            or expanded.total() != plan['lines'] or 2 * expanded.total() != plan['cost']):
        raise ValueError('合并后有漏注、重注、额外组合或金额变化')


def merge_tickets(plan):
    import numpy as np
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csc_matrix

    # Enumerate every Cartesian product wholly contained in the original set.
    boxes = {tuple(line): [i] for i, line in enumerate(plan['tickets'])}
    for j in range(len(plan['numbers'])):
        buckets = defaultdict(dict)
        for row, ids in boxes.items():
            buckets[row[:j]+row[j+1:]][row[j]] = ids
        for rest, values in buckets.items():
            for size in (2, 3):
                for subset in combinations([c for c in CODES if c in values], size):
                    row = rest[:j] + (''.join(subset),) + rest[j:]
                    boxes[row] = [i for c in subset for i in values[c]]

    keys = list(boxes)
    matrix = np.zeros((LINES, len(keys)))
    for j, row in enumerate(keys):
        matrix[boxes[row], j] = 1
    constraints = [LinearConstraint(csc_matrix(matrix), 1, 1)]
    # Minimize rows first, then singletons, then additional marks within rows.
    singles = (matrix.sum(0) == 1).astype(float)
    marks = np.array([sum(len(cell)-1 for cell in row) for row in keys])
    for objective in (np.ones(len(keys)), singles, marks):
        solution = milp(objective, integrality=1, bounds=Bounds(0, 1), constraints=constraints,
                        options={'mip_rel_gap': 0.0})
        if not solution.success or solution.mip_gap != 0:
            raise RuntimeError('未能确认最少行数，停止输出合并表')
        optimum = round(solution.fun)
        constraints.append(LinearConstraint(objective, optimum, optimum))
    rows = [dict(row=list(keys[j]), count=len(boxes[keys[j]])) for j in np.flatnonzero(solution.x > .5)]
    rows.sort(key=lambda item: (-item['count'], item['row']))
    verify_merged(plan, rows)
    return rows


def describe(plans, full=False, merged=None):
    lines = ['两种方案任选其一，每注2元。3 主胜，1 平局，0 客胜。']
    for game, (label, _) in GAMES.items():
        plan = plans.get(game)
        if not plan:
            lines.append(label + ' · 有效场次不足')
            continue
        slots = ' '.join(f'{i:02d}' for i in plan['numbers'])
        lines.append(f"**{label} · 75注 · ¥150**　场号 {slots}")
        if merged and game in merged:
            items = merged[game]
            single = sum(r['count'] == 1 for r in items)
            if plan.get('format') == FIVE:
                lines.append('五张复式 · 每张1倍，连写数字全勾。左起为张号、各场选择、注数和金额。')
            else:
                lines.append(f"最少{len(items)}行 · {len(items)-single}行复式＋{single}行单式。每行独立，连写数字全勾，1倍。")
            if game == 'nine':
                blanks = ' '.join(f'{n:02d}' for n in range(1, 15) if n not in plan['numbers'])
                lines.append(f"留空场号 {blanks}")
            table = [f"{i:02d}  {' '.join(r['row'])}  {r['count']}注 {2*r['count']}元"
                     for i, r in enumerate(items, 1)]
            lines.append('```text\n' + '\n'.join(table) + '\n```')
        if full:
            rows = [f'{j:02d}   {s}' for j, s in enumerate(plan['tickets'], 1)]
            lines.extend(['<details><summary>展开' + label + '全部75注，按上方场号从左到右读取</summary>',
                          '```text\n' + '\n'.join(rows) + '\n```', '</details>'])
    return lines


def tracking_summary(records, report_day=None):
    zone = ZoneInfo('Asia/Shanghai')
    day = report_day or datetime.now(zone).date()
    lines = []
    totals = {game: [0, 0] for game in GAMES}
    pending = []
    for r in sorted(records.values(), key=lambda x: x.get('number', '')):
        if not r.get('results') or not r.get('drawn'):
            if r.get('drawing', '9999-12-31') < str(day):
                pending.append(r['number'])
            continue
        drawn = date.fromisoformat(r['drawn'])
        if drawn >= day:
            continue
        checked = datetime.fromisoformat(r['checked']).astimezone(zone)
        due = max(drawn + timedelta(days=1), checked.date() + timedelta(days=int(checked.hour >= 12)))
        details = []
        cost = gross = 0
        for game, result in r['results'].items():
            totals[game][0] += result['cost']
            totals[game][1] += result['winnings']
            cost += result['cost']
            gross += result['winnings']
            title, n = GAMES[game]
            slips = '、'.join(map(str, result['perSlip']))
            awards = f"一等奖 {result['first']} 注"
            if game == 'sfc':
                awards += f"，二等奖 {result['second']} 注"
            details.append(f"{title} · 第1至5张命中 {slips} 场，最高 {result['best']}/{n}，"
                           f"{awards}，奖金 {result['winnings']:,} 元，本期净额 {result['net']:+,} 元")
        if due == day:
            lines.append(f"第{r['number']}期 · {drawn} 开奖 · 五张版模拟核奖")
            lines.extend(details)
            lines.append(f'本期投入 {cost:,} 元，奖金 {gross:,} 元，税前净盈亏 {gross-cost:+,} 元')
    if pending:
        lines.append('第'+'、'.join(pending)+'期赛果或奖金待核，暂不计入盈亏。')
    for game, (label, _) in GAMES.items():
        rows = [r for r in records.values() if game in r['games']]
        if not rows:
            continue
        results = [r['results'][game] for r in rows if r.get('drawn') and r['drawn'] < str(day) and r.get('results')]
        counts = f'已核 {len(results)} 期，待核 {len(rows)-len(results)} 期'
        counts += f'，全中 {sum(x["first"] > 0 for x in results)} 期'
        if game == 'sfc':
            counts += f'，最高13场 {sum(x["best"] == 13 for x in results)} 期'
        cost, gross = totals[game]
        if cost:
            counts += f'，累计税前净盈亏 {gross-cost:+,} 元'
        lines.append(label + ' · ' + counts)
    cost, gross = map(sum, zip(*totals.values()))
    if cost:
        lines.append(f'正式五张版模拟累计 · 投入 {cost:,} 元，奖金 {gross:,} 元，税前净盈亏 {gross-cost:+,} 元。'
                     '每套150元，仅计已核期次，不含历史回测。')
    return lines


def latest_tracking():
    import httpx
    urls = [PUBLIC + LEDGER, 'https://api.github.com/repos/huanglu1987/titan007-bot-152/contents/'+LEDGER+'?ref=reports']
    for url in urls:
        try:
            response = httpx.get(url, timeout=6, headers={'Accept':'application/vnd.github.raw+json'})
            response.raise_for_status()
            return tracking_summary(json.loads(response.content))
        except (httpx.HTTPError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return ['足彩开奖跟踪暂时无法读取，待核。']
