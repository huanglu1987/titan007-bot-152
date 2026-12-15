"""球探技术统计。每条记录仅更新该队未来比赛的历史状态。"""
import re,sys
from collect import *
from lxml import html
import titan
TAGS={4:'射门',5:'射正',7:'危险进攻',11:'控球率',47:'预期进球(xG)'}
def fields(b,r):
    s=b.decode('utf-8-sig','replace')
    sid=re.search(r'var scheduleID\s*=\s*(\d+)',s)
    tm=re.search(r"""var strTime\s*=\s*['"](.{16})""",s)
    if not sid or int(sid[1])!=r['sid'] or not tm or tm[1]!=r['at']:return {'reason':'时间或编号未通过'}
    if not re.search(r'var state\s*=\s*-1\s*;',s):return {'reason':'未完场'}
    out={}
    def accept(k,v1,v2):
        try:x,y=float(v1.strip('%')),float(v2.strip('%'))
        except ValueError:return
        if not (0<x+y and 0<=min(x,y)<=max(x,y)<=(12 if k==47 else 300)):return
        if k==11 and abs(x+y-100)>1:return
        out[str(k)]=[x,y]
    a=re.search(r'var techStatisticData\s*=\s*"(.*?)"',s)
    if a and a[1].startswith('[[0,'):
        whole=a[1].split('],['+'1,[',1)[0]
        for i,h,v in re.findall(r"\[(\d+),'([^']*)','([^']*)',",whole):
            if int(i) in TAGS and i not in out:accept(int(i),h,v)
    else:
        mapping={v:k for k,v in TAGS.items()}
        for div in html.fromstring(s).xpath('//div[@class="data"]'):
            t=div.xpath('./span/text()')
            if len(t)==3 and t[1] in mapping and str(mapping[t[1]]) not in out:
                accept(mapping[t[1]],t[0],t[2])
    if '4' in out and '5' in out and any(a>b for a,b in zip(out['5'],out['4'])):out.pop('5')
    return out or {'reason':'缺少可核技术统计'}
def run():
    # 以历史可用度高的联赛为子样本，绝不基于比分或技术表现选取。
    frame=[{k:r[k] for k in ('sid','at')} for r in read(HISTORY)
           if '2024-08-01'<=r['at']<'2026-12-11' and (r['lg'] in {'36','8','11','31','34'} or
               (r['at']>='2025-07-01' and r['lg'] in {'37','9','16','23','30','5','4'}))]
    print('planned',len(frame),sum(r['at']<'2026-10-01' for r in frame),flush=True)
    sum_pre=sum(r['at']<'2026-10-01' for r in frame)
    folder=W/'tech'
    def take(r):
        p=folder/f"{r['sid']}.gz"
        if p.exists():return next(read(p))
        try:
            b=titan.get(f"https://live.titan007.com/detail/{r['sid']}cn.htm")
            v=fields(b,r)
        except ValueError as e:
            if any('HTTP '+str(q) in str(e) for q in (401,403,429,451)):raise
            v={'reason':str(e)[:65]}
        row=r|v
        write(p,[row])
        return row
    counts=Counter()
    result=[]
    with ThreadPoolExecutor(4) as pool:
        for i,row in enumerate(pool.map(take,frame),1):
            counts.update(list(row))
            if not row.get('reason'):result.append(row)
            if i%500==0 or i in (15,100,len(frame)):print(i,dict(counts),flush=True)
            if i==sum_pre:write(D/'技术训练.gz',result)
    write(D/'技术全期.gz',result)
if __name__=='__main__':
    run()
