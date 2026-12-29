"""Traditional Chinese 14-match lottery: official issues, model forecasts and coupon budget."""
from __future__ import annotations

import argparse
from dataclasses import asdict,dataclass
from datetime import date,datetime,timedelta
import json
import math
from pathlib import Path
import re
from urllib.parse import urljoin,urlparse
import unicodedata

import httpx
from lxml import html

import lottery_plans as plans
import bot293
import predict as p
import predict152 as official
from league188 import allowed

OFFICIAL_INDEX='https://www.sporttery.cn/ctzc/zcgg/'
PROVINCIAL_INDEX='https://www.wztc.cn/zczq/'
BUDGET=150
LABELS=('主胜','平局','客胜')
CODES=('3','1','0')
HEADER=('期号','赛制','序号','主队','客队','比赛日期')
DATE_PATTERN=r'\d{4}-\d{2}-\d{2}'
TIME_PATTERN=DATE_PATTERN+r'\s+\d{1,2}:\d{2}'
RANGE=re.compile(r'(\d{1,2})月(\d{1,2})日\s*[-—至－]\s*(\d{1,2})月(\d{1,2})日')


@dataclass(frozen=True)
class Match:
    number:int
    league:str
    home:str
    away:str
    day:str


@dataclass(frozen=True)
class Issue:
    number:str
    opening:str
    closing:str
    drawing:str
    source:str
    matches:tuple[Match,...]


class UnresolvedAdjustment(ValueError):
    pass


def issue_record(issue):
    value=asdict(issue);value['matches']=list(value['matches'])
    return value


def clean(value):
    return ' '.join(value.split())


def fetch(url):
    if urlparse(url).hostname not in ('www.sporttery.cn','www.wztc.cn'):
        raise ValueError('非指定体彩公开公告来源')
    response=httpx.get(url,timeout=12,follow_redirects=True)
    response.raise_for_status()
    if urlparse(str(response.url)).hostname not in ('www.sporttery.cn','www.wztc.cn'):
        raise ValueError('公告跳转至非指定来源')
    return html.fromstring(response.content)


def issue_tables(doc,source):
    """Only accept complete, ordered 14-match tables with explicit sale deadlines."""
    issues=[]
    for table in doc.xpath('//table'):
        records=[[clean(c.text_content()) for c in row.xpath('./td|./th')] for row in table.xpath('.//tr')]
        if not records or tuple(records[0])!=HEADER:continue
        number=None;league=None;matches=[]
        for row in records[1:]:
            if len(row)<4 or not re.fullmatch(DATE_PATTERN,row[-1]) or not row[-4].isdigit():continue
            prefix=row[:-4]
            for item in prefix:
                match=re.fullmatch(r'第(\d{5})期',item)
                if match:number=match[1]
                elif item:league=item
            if not league:raise ValueError('足彩表缺赛事名称')
            matches.append(Match(int(row[-4]),league,row[-3],row[-2],row[-1]))
        if len(matches)!=14:continue
        if not number or [m.number for m in matches]!=list(range(1,15)) or any(not m.home or not m.away for m in matches):
            raise ValueError('14场期号、场次或球队字段异常')
        text=clean(table.text_content())
        values=[re.search(label+r'\s*[：:]\s*('+pattern+r')',text) for label,pattern in
                [('开售时间',TIME_PATTERN),('停售时间',TIME_PATTERN),('开奖日期',DATE_PATTERN)]]
        if not all(values):raise ValueError(f'第{number}期缺开售、停售或开奖日期')
        opening,closing,drawing=[clean(x[1]) for x in values]
        if datetime.fromisoformat(opening)>=datetime.fromisoformat(closing):raise ValueError('足彩销售时间顺序异常')
        issues.append(Issue(number,opening,closing,drawing,source,tuple(matches)))
    return issues


def published(url):
    match=re.search(r'/(\d{4})/?(\d{2})/?(\d{2})/',url)
    if not match:raise ValueError('公告URL缺发布日期')
    return date(*map(int,match.groups()))


def notice_range(title,pubdate):
    match=RANGE.search(title)
    if not match:return None
    sm,sd,em,ed=map(int,match.groups())
    start=min((date(pubdate.year+offset,sm,sd) for offset in (-1,0,1)),key=lambda d:abs((d-pubdate).days))
    end=date(start.year+int((em,ed)<(sm,sd)),em,ed)
    return start,end


def notices(index,day):
    links={}
    for anchor in fetch(index).xpath('//a[@href]'):
        title=clean(anchor.text_content());url=urljoin(index,anchor.get('href'))
        if '足球彩票' not in title:continue
        try:pub=published(url)
        except ValueError:continue
        if pub<=day:links[url]=(title,pub)
    candidates=[]
    for url,(title,pub) in links.items():
        if '奖期竞猜场次安排' not in title:continue
        span=notice_range(title,pub)
        if span and span[0]<=day<=span[1]:candidates.append((pub,url))
    if not candidates:raise ValueError('公告未覆盖当天，无法判断是否有停售期')
    candidates.sort(reverse=True)
    selected=[]
    for pub,url in candidates:
        listed=issue_tables(fetch(url),url)
        if not listed:raise ValueError('公告未解析到完整14场期次')
        selected.extend(x for x in listed if datetime.fromisoformat(x.closing).date()==day)
    result={}
    for issue in reversed(selected):result[issue.number]=issue
    # Check subsequent official adjustments or purchase reminders that identify
    # an affected issue. Use complete replacements only, never infer new rows.
    for url,(title,pub) in sorted(links.items(),key=lambda x:x[1][1]):
        if pub<candidates[-1][0] or not any(x in title for x in ('调整','购彩提醒')):continue
        if not result:continue
        doc=fetch(url);text=clean(doc.text_content())
        affected=[number for number in result if number in title or re.search(rf'第?{number}期',text)]
        if not affected:continue
        replacement={x.number:x for x in issue_tables(doc,url)}
        for number in affected:
            if number not in replacement:raise UnresolvedAdjustment(f'第{number}期有调整或提醒，未解析到完整替代场次；请核对 {url}')
            issue=replacement[number]
            if datetime.fromisoformat(issue.closing).date()==day:result[number]=issue
            else:result.pop(number)
    return sorted(result.values(),key=lambda x:(x.closing,x.number))


def load_issues(day):
    errors=[]
    for index in (OFFICIAL_INDEX,PROVINCIAL_INDEX):
        try:return notices(index,day),errors
        except UnresolvedAdjustment:raise
        except (httpx.HTTPError,ValueError,OSError) as error:errors.append(f'{urlparse(index).hostname}：{error}')
    raise RuntimeError('体彩公告未核实；'+'；'.join(errors))


def norm(value):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',value))


ALIASES={
    '英超':(('曼联','曼彻斯特联'),('曼城','曼彻斯特城'),('热刺','托特纳姆热刺'),('纽卡斯尔','纽卡斯尔联'),('西汉姆','西汉姆联'),('诺丁汉','诺丁汉森林'),('阿斯顿维拉','维拉'),('狼队','伍尔弗汉普顿')),
    '英冠':(('狼队','伍尔弗汉普顿'),('卡迪夫城','加的夫城'),('女王公园','女王公园巡游者'),('南安普顿','南安普敦'),('雷克瑟姆','雷克斯汉姆'),('米德尔斯堡','米德尔斯伯勒'),('西布罗姆','西布罗姆维奇'),('谢菲联','谢菲尔德联')),
}


LEAGUE_NAMES = {'巴甲': '巴西甲', '意大利杯': '意杯', '欧冠': '欧冠杯', '欧罗巴': '欧罗巴杯', '瑞超': '瑞典超', '英联赛杯': '英联杯', '西国王杯': '西杯'}
# Sources use different transliterations within the same competition.
TEAM_NAMES = {
    '世界杯': {'刚果民主共和国': '刚果(金)'},
    '亚冠精英': {'武里南联': '布里兰', '拉查布里府': '叻武里'},
    '巴甲': {'瑞模贝雷': '里莫', '米拉索': '米拉索尔'},
    '巴西杯': {'米拉索': '米拉索尔'},
    '德乙': {'奥斯纳布鲁克': '奥斯纳布吕克', '布伦瑞克': '不伦瑞克', '比勒菲尔德': '比勒费尔德', '荷尔斯泰因': '基尔'},
    '德国杯': {'云达不莱梅': '云达不来梅', '埃尔沃斯贝格': '埃尔沃斯堡', 'RB莱比锡': '莱比锡红牛'},
    '德甲': {'荷尔斯泰因': '基尔', '云达不莱梅': '云达不来梅', 'RB莱比锡': '莱比锡红牛', '埃尔沃斯贝格': '埃尔沃斯堡', '埃弗斯堡': '埃尔沃斯堡'},
    '意大利杯': {'弗洛西诺尼': '弗洛西诺内'},
    '意甲': {'弗洛西诺尼': '弗洛西诺内'},
    '挪超': {'萨普斯堡': '萨尔普斯堡', '桑德菲杰': '桑纳菲尤尔'},
    '欧冠': {'巴黎圣日耳曼': '巴黎圣日尔曼', '古比斯': '库奥皮奥', '索非亚列夫斯基': '索菲亚列夫斯基', '圣吉罗斯': '圣吉尔联合', 'AEK雅典': '雅典AEK', '葡萄牙体育': '里斯本竞技', 'RB莱比锡': '莱比锡红牛', '埃因霍温': 'PSV埃因霍温'},
    '欧协联': {'赫塔菲': '赫塔费', '林肯红魔': '林肯红色小鬼', '古比斯': '库奥皮奥'},
    '欧罗巴': {'古比斯': '库奥皮奥', '比亚韦斯托克雅盖隆': '比亚韦斯托克', '比尔森胜利': '比尔森', '索非亚列夫斯基': '索菲亚列夫斯基', '圣吉罗斯': '圣吉尔联合', '塞尔塔': '维戈塞尔塔', '萨尔茨堡红牛': '萨尔茨堡'},
    '法乙': {'红星': '圣旺红星', 'USL敦刻尔克': '敦刻尔克', '波城': '波城FC'},
    '法国杯': {'红星': '圣旺红星'},
    '法甲': {'巴黎圣日耳曼': '巴黎圣日尔曼'},
    '瑞超': {'索尔纳': 'AIK索尔纳', '奥尔格里特': '厄尔格里特', '布洛马波卡纳': '布鲁马波卡纳', '瓦斯特拉斯': '韦斯特罗斯'},
    '英冠': {'莱斯特城': '莱切斯特城', '牛津联队': '牛津联', '朴茨茅斯': '朴次茅斯', '布里斯托城': '布里斯托尔城', '雷克瑟姆': '雷克斯汉姆', '谢菲尔德联队': '谢菲尔德联', '狼队': '伍尔弗汉普顿', '卡迪夫城': '加的夫城'},
    '英联赛杯': {'朴茨茅斯': '朴次茅斯'},
    '英超': {'莱斯特城': '莱切斯特城'},
    '荷乙': {'邓伯什': '登博思'},
    '荷甲': {'埃因霍温': 'PSV埃因霍温'},
    '葡超': {'卡萨比亚': '卡萨皮亚', '葡萄牙体育': '里斯本竞技', '摩里伦斯': '摩雷伦斯'},
    '西甲': {'塞尔塔': '维戈塞尔塔', '赫塔菲': '赫塔费'},
}

def team_name(league,name):
    name=TEAM_NAMES.get(league,{}).get(norm(name),norm(name))
    return next((norm(group[0]) for group in ALIASES.get(league,()) if name in map(norm,group)),name)


def same_match(match,row):
    league=norm(match.league)
    return (norm(row['league']) in (league,LEAGUE_NAMES.get(league)) and row['at'][:10]==match.day and
            team_name(league,row['home'])==team_name(league,match.home) and
            team_name(league,row['away'])==team_name(league,match.away))


def schedule(issue,reference):
    end=datetime.combine(max(date.fromisoformat(x.day) for x in issue.matches),datetime.max.time())
    rows,notes,_=p.fixtures(reference,end,refresh=True,reference=reference)
    by_id={r['sid']:r for r in rows}
    fallback=[]
    # Use only same-day saved schedule pages for a date explicitly reported as
    # unavailable. Their exact issue identity and status still have to match.
    for message in notes:
        day_match=re.match(r'(\d{4}-\d{2}-\d{2}) 赛程页未取到',message)
        if not day_match:continue
        path=p.CACHE/'next'/f'{day_match[1]}.json'
        if path.is_file() and datetime.fromtimestamp(path.stat().st_mtime,p.ZONE).date()==reference.date():
            for row in json.loads(path.read_text()):
                if not row.get('status') and row['at']>reference.strftime(p.FMT):
                    by_id.setdefault(row['sid'],row)
            fallback.append(day_match[1])
    if fallback:notes.append('以下赛程使用当天已留存的球探清单，实时赛程刷新失败：'+'、'.join(fallback))
    result={};missing=[]
    for match in issue.matches:
        found=[r for r in by_id.values() if same_match(match,r) and not r.get('status') and r['at']>reference.strftime(p.FMT)]
        if len(found)!=1 or not allowed(found[0]):missing.append(f'{match.number:02d} {match.home} vs {match.away}：赛程非唯一、未获取或不在模型白名单')
        else:result[match.number]=found[0]
    if len({r['sid'] for r in result.values()})!=len(result):raise ValueError('足彩场次匹配重复球探编号')
    return result,missing,notes


def model_row_valid(row,reference):
    try:
        at=datetime.fromisoformat(row['at']);generated=datetime.fromisoformat(row['forecast_at']);q=row['tierInput'][1:]
        return (row.get('model_version')==bot293.VERSION and row.get('outcome_version')==bot293.VERSION and
                row.get('balanced') in LABELS and generated<=reference<at and generated<at and
                len(q)==3 and all(math.isfinite(v) and 0<=v<=1 for v in q) and abs(sum(q)-1)<1e-6 and official.eligible(row,bot293))
    except (ValueError,TypeError,KeyError):return False


def coupon(probabilities,picks,budget=BUDGET):
    """Maximise covered 14-result probability mass under a single multiple ticket.

    Every option set includes the unchanged balanced-model first choice.
    The objective uses the product of per-match probability masses.
    """
    if len(probabilities)!=14 or len(picks)!=14:raise ValueError('必须有完整14场模型预测')
    if budget<2:raise ValueError('预算不足一注')
    states={1:(0.0,())}
    for q,first in zip(probabilities,picks,strict=True):
        if len(q)!=3 or not all(math.isfinite(x) and 0<=x<=1 for x in q) or abs(sum(q)-1)>1e-6 or first not in LABELS:
            raise ValueError('模型概率或首选无效')
        order=[LABELS.index(first),*sorted((i for i in range(3) if LABELS[i]!=first),key=lambda i:(-q[i],i))]
        new={}
        for count,(score,plan) in states.items():
            for n in (1,2,3):
                cost=count*n;mass=sum(q[i] for i in order[:n])
                if cost*2>budget or mass<=0:continue
                candidate=(score+math.log(mass),plan+(tuple(sorted(order[:n])),))
                if cost not in new or candidate[0]>new[cost][0]:new[cost]=candidate
        states=new
    count,(_,plan)=max(states.items(),key=lambda x:(x[1][0],-x[0]))
    return plan,count,count*2


def build(issue,reference):
    if reference>=datetime.fromisoformat(issue.closing):return {'issue':issue_record(issue),'status':'已停售','matches':[],'notes':[]}
    path=p.CACHE/'lottery14'/f'{issue.number}-{reference.date()}.json'
    prior=p.cache_get(path,86400) or {}
    if prior.get('issue')==issue_record(issue) and prior.get('status')=='完整' and all(model_row_valid(x['model'],reference) for x in prior.get('matches',[])) and len(prior.get('matches',[]))==14:
        return prior
    matched,missing,notes=schedule(issue,reference)
    noon=p.cache_get(p.CACHE/'noon'/f'{reference.date()}.json',86400) or {}
    frozen={r['sid']:r for r in noon.get('rows',[])}
    obtained={};todo=[]
    for r in matched.values():
        saved=frozen.get(r['sid'])
        if saved and all(saved.get(k)==r[k] for k in ('at','home','away','lg','neutral')) and model_row_valid(saved,reference):obtained[r['sid']]=saved
        else:todo.append(dict(r))
    if todo:
        rows,remarks,generated=official.forecast(todo,reference=reference,refresh=True,noon=True,backend=bot293)
        notes.extend(remarks)
        for row in rows:
            row['forecast_at']=generated.isoformat(sep=' ',timespec='seconds')
            if model_row_valid(row,generated):obtained[row['sid']]=row
        reference=generated
    if p.now()>=datetime.fromisoformat(issue.closing):return {'issue':issue_record(issue),'status':'已停售','matches':[],'notes':notes}
    complete=[]
    for match in issue.matches:
        if match.number not in matched:continue
        r=obtained.get(matched[match.number]['sid'])
        if not r or not model_row_valid(r,reference):missing.append(f'{match.number:02d} {match.home} vs {match.away}：固定五家初赔或均衡版赛前结果不足')
        else:complete.append({'fixture':asdict(match),'model':r})
    output={'issue':issue_record(issue),'status':'完整' if not missing else '不完整','matches':complete,'notes':list(dict.fromkeys(notes+missing))}
    p.cache_put(path,output)
    return output


def render(output):
    issue=output['issue'];lines=[f'## 传统足彩14场胜负彩 第{issue["number"]}期',f'停售（北京）：{issue["closing"]}；开奖：{issue["drawing"]}',f'来源：{issue["source"]}']
    if output['status']=='已停售':return '\n'.join(lines+['已停售，不再生成推荐。'])
    lines.extend(plans.describe(output['plans'],full=True,merged=output['merged']))
    lines.extend(['','| 场次 | 对阵 | 北京开球 | 主胜 | 平局 | 客胜 | 均衡版首选 |','|---|---|---|---:|---:|---:|---|'])
    for entry in output['matches']:
        m,r=entry['fixture'],entry['model']
        probs=r['fusionBal']
        lines.append(f'| {m["number"]:02d} | {m["home"]} vs {m["away"]} | {r["at"]} | {probs[0]} | {probs[1]} | {probs[2]} | {r["balanced"]} |')
    if output['matches']:lines.append('赛前预测时间：'+'；'.join(sorted({r['model']['forecast_at'] for r in output['matches']})))
    lines.extend('- 数据提示：'+x for x in output['notes'])
    return '\n'.join(lines)


def public_issue(output):
    """Publish only issue identity, predictions and the coupon, never model inputs."""
    issue=output['issue'];models={x['fixture']['number']:x for x in output['matches']}
    matches=[]
    for official_match in issue['matches']:
        item=dict(official_match); entry=models.get(item['number'])
        if entry:
            model=entry['model']
            item.update(sid=model['sid'],kickoff=model['at'],forecast_at=model['forecast_at'],
                        probabilities=model['fusionBal'],first=model['balanced'])
        matches.append(item)
    result={k:issue[k] for k in ('number','opening','closing','drawing','source')}
    result.update(state={'完整':'complete','不完整':'incomplete','已停售':'closed'}[output['status']],matches=matches,notes=output['notes'])
    result['plans']=output['plans']
    result['merged']=output['merged']
    return result


def manifest_path(day):
    return p.RESULTS/'14场胜负彩'/f'{day}.json'


def save_manifest(day,issues,notes=(),state=None,source=OFFICIAL_INDEX):
    if state is None:
        state=('no_issue' if not issues else 'complete' if all(x['state']=='complete' for x in issues)
               else 'closed' if all(x['state']=='closed' for x in issues) else 'incomplete')
    manifest={'schema':2,'date':str(day),'state':state,'source':source,'model':'均衡版','budget':BUDGET,
              'generated':p.now().isoformat(timespec='seconds'),'issues':issues,'notes':list(notes)}
    manifest['published']=True
    manifest['tracking']=plans.latest_tracking()
    p.cache_put(manifest_path(day),manifest)
    for line in manifest['tracking']:print('足彩开奖跟踪 · '+line)
    return manifest


def run(day=None,prepare=False):
    reference=p.now();day=day or reference.date()
    if day!=reference.date():raise ValueError('只为当前北京日期生成足彩推荐')
    # A repeat invocation must use the original published predictions even after closing.
    previous=p.cache_get(manifest_path(day),86400) or {}
    if not prepare and previous.get('schema')==2 and any(i.get('plans') for i in previous.get('issues',[])) and previous.get('published'):
        for item in previous['issues']:
            saved=p.RESULTS/'14场胜负彩'/f'第{item["number"]}期-{day:%Y%m%d}.md'
            print('\n'.join(line for line in saved.read_text().splitlines() if not re.fullmatch(r'\d{2}   [310]{9,14}',line)))
            print(f'14场胜负彩推荐文件：{saved}')
        for line in previous['tracking']:print('足彩开奖跟踪 · '+line)
        return previous['issues']
    try:issues,source_notes=load_issues(day)
    except (RuntimeError,ValueError,OSError) as error:
        notes=[f'当天官方期次尚未确认（{type(error).__name__}：{error}）']
        if not prepare:save_manifest(day,[],notes,state='unavailable')
        print('足彩14场：'+notes[0]);return []
    archived=[]
    for issue in issues:
        try:output=build(issue,reference)
        except Exception as error:
            output={'issue':issue_record(issue),'status':'不完整','matches':[],
                    'notes':[f'赛前模型数据核验未完成（{type(error).__name__}）']}
        output['plans']=plans.make_plans(output['matches'])
        output['merged']={game:plans.merge_tickets(plan) for game,plan in output['plans'].items()}
        output['notes'].extend(source_notes)
        archived.append(public_issue(output))
        if prepare:
            print(f'足彩第{issue.number}期：{output["status"]}，赛前匹配 {len(output["matches"])} 场。')
            continue
        text=render(output)
        dest=p.RESULTS/'14场胜负彩'/f'第{issue.number}期-{day:%Y%m%d}.md'
        dest.parent.mkdir(parents=True,exist_ok=True);temp=dest.with_suffix('.tmp');temp.write_text(text+'\n',encoding='utf-8');temp.replace(dest)
        print('\n'.join(line for line in text.splitlines() if not re.fullmatch(r'\d{2}   [310]{9,14}',line)));print(f'14场胜负彩推荐文件：{dest}')
    if prepare:return issues
    save_manifest(day,archived,source_notes,source=PROVINCIAL_INDEX if source_notes else OFFICIAL_INDEX)
    return issues


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');args=parser.parse_args()
    run(prepare=args.prepare)
