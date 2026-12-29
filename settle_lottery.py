"""Verify both public draw records before scoring the frozen recommendations."""
from datetime import date, datetime
import json
import os
import re

import httpx
from lxml import html

import archive
from lottery_plans import LEDGER, FIVE, tracking_summary, verify_merged

HISTORY = 'https://caipiao.eastmoney.com/pub/Result/History/sfc'
DETAIL = 'https://m.quncai.com/kjgg/fbNewDetail.php?lotType=5&periodNumber='


def tables(url):
    response = httpx.get(url, timeout=15, follow_redirects=True)
    response.raise_for_status()
    doc = html.fromstring(response.content)
    for table in doc.xpath('//table'):
        yield [[' '.join(c.text_content().split()) for c in row.xpath('./td|./th')]
               for row in table.xpath('.//tr')]


AWARDS = ('一等奖', '二等奖', '任选九场一等奖')


def amounts(fields):
    values = []
    for field in fields:
        if not re.fullmatch(r'(?:\d+|\d{1,3}(?:,\d{3})+)', field):
            raise ValueError('开奖金额或注数缺失')
        values.append(int(field.replace(',', '')))
    if len(values) != 6 or any(bool(c) != bool(p) for c, p in zip(values[::2], values[1::2])):
        raise ValueError('中奖注数与奖金不符')
    return values


def history():
    rows = {}
    for table in tables(HISTORY):
        for row in table:
            if len(row) >= 13 and re.fullmatch(r'\d{5}', row[0]) and re.fullmatch('[310]{14}', row[3]):
                try:
                    rows[row[0]] = (row[3], date.fromisoformat(row[1][:10]).isoformat(), amounts(row[7:13]))
                except ValueError:
                    print('奖金或日期待核', row[0])
    if not rows:
        raise ValueError('开奖历史缺少有效期次')
    return rows


def detail(number):
    response = httpx.get(DETAIL + number, timeout=15, follow_redirects=True)
    response.raise_for_status()
    doc = html.fromstring(response.content)
    text = ' '.join(doc.xpath('string(//body)').split())
    match = re.search(r'第(\d{5})期\s+(\d{4}-\d\d-\d\d)\s+[\d:.]+\s+([310]{14})\s', text)
    if not match or match[1] != number:
        raise ValueError('开奖期号或赛果待核')
    rows = doc.xpath('//table[.//tr[1]//*[normalize-space(.)="彩果"]]//tr')[1:]
    pairs = [(''.join(r[0].text_content().split()), r[-1].text_content().strip()) for r in rows if len(r) >= 3]
    if pairs != list(zip(map(str, range(1, 15)), match[3])):
        raise ValueError('逐场开奖表与序列不一致')
    table = doc.xpath('//table[.//tr[1]//*[normalize-space(.)="每注奖金"]]//tr')[1:]
    prizes = [[c.text_content().strip() for c in r.xpath('./td|./th')] for r in table]
    if len(prizes) != 3 or any(len(r) != 3 or r[0] != label for r,label in zip(prizes, AWARDS)):
        raise ValueError('奖金表待核')
    return match[3], match[2], amounts([value for row in prizes for value in row[1:]])


def score(plan, draw):
    actual = ''.join(draw[i-1] for i in plan['numbers'])
    hits = [sum(a == b for a, b in zip(line, actual, strict=True)) for line in plan['tickets']]
    return dict(best=max(hits), first=hits.count(len(actual)), second=hits.count(13))


def account(game, plan, rows, draw, prizes):
    if plan.get('format') != FIVE:
        raise ValueError('只结算五张正式版')
    verify_merged(plan, rows)
    result = score(plan, draw)
    actual = ''.join(draw[i-1] for i in plan['numbers'])
    per_slip = [sum(code in cell for code, cell in zip(actual, r['row'], strict=True)) for r in rows]
    first, second = (prizes[1], prizes[3]) if game == 'sfc' else (prizes[5], 0)
    if max(per_slip) != result['best'] or (result['first'] and not first) or (result['second'] and not second):
        raise ValueError('缺少对应奖级单注奖金或命中数不一致')
    gross = result['first']*first + result['second']*second
    return dict(result, perSlip=per_slip, firstUnit=first, secondUnit=second, cost=plan['cost'],
                winnings=gross, net=gross-plan['cost'])


def settle(record, published):
    number = record['number']
    confirmed = detail(number)
    if published.get(number) != confirmed:
        raise ValueError('两处开奖数据未齐或不一致')
    draw, drawn, prizes = confirmed
    day = date.fromisoformat(record['day'])
    if not day <= date.fromisoformat(drawn) <= archive.today():
        raise ValueError('实际开奖日期待核')
    manifest = archive.validate_lottery(day, json.loads(archive.read_blob(record['snapshot'])))
    issue = next(i for i in manifest['issues'] if i['number'] == number)
    if set(issue['plans']) != set(record['games']) or issue['drawing'] != record['drawing']:
        raise ValueError('封存方案与期次登记不符')
    results = {game: account(game, plan, issue['merged'][game], draw, prizes)
               for game, plan in issue['plans'].items()}
    return dict(record, draw=draw, drawn=drawn, results=results, sources=[HISTORY, DETAIL+number],
                checked=datetime.now(archive.ZONE).isoformat(timespec='seconds'))


def main():
    head, base, _ = archive.state('lottery')
    sha = archive.tree(base).get(LEDGER)
    if not sha:
        print('暂无封存期次')
        return
    records = json.loads(archive.read_blob(sha))
    due = [row for row in records.values() if 'results' not in row and row['drawing'] <= str(archive.today())]
    # Also exercise both live sources in a manual check before the first issue is due.
    if not due and os.getenv('GITHUB_EVENT_NAME') == 'workflow_dispatch':
        published = history()
        number = max(published)
        if detail(number) != published[number]:
            raise ValueError('开奖源交叉验证失败')
        print('已交叉验证公开开奖源', number)
    if due:
        published = history()
        changed = False
        for row in due:
            try:
                records[row['number']] = settle(row, published)
                changed = True
            except (httpx.HTTPError, ValueError, StopIteration) as exc:
                print('保留待核，稍后重试', row['number'], type(exc).__name__)
        if changed:
            content = json.dumps(records, ensure_ascii=False, indent=2)+'\n'
            entry = dict(path=LEDGER, mode='100644', type='blob', content=content)
            new = archive.api('/git/trees', 'POST', {'base_tree':base, 'tree':[entry]})['sha']
            commit = archive.api('/git/commits', 'POST', dict(message='核对已开奖足彩推荐', parents=[head], tree=new))
            archive.api('/git/refs/heads/reports', 'PATCH', dict(sha=commit['sha'], force=False))
            if archive.tree(archive.state('lottery')[1]).get(LEDGER) != archive.blob_id(content):
                raise RuntimeError('开奖跟踪写后核验失败')
    print('\n'.join(tracking_summary(records)))


if __name__ == '__main__':
    main()
