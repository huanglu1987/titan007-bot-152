"""过往比赛的半场、排名及历史市场信息。仅在该场开赛至少 32 小时后更新球队状态。"""
from collect import *
from lxml import html
import titan
import random
def extract(raw):
    text=raw.decode('gb18030' if b'gb2312' in raw[:600].lower() else 'utf-8-sig','replace')
    def num(x):
        return float(x) if x and re.fullmatch(r'-?\d+(?:\.\d+)?',x) else None
    def rank(s):
        m=re.search(r'\[[^\]\d]{0,2}(\d{1,2})\]',s)
        return int(m[1]) if m else 0
    for row in html.fromstring(text).xpath('//table[@id="table_live"]//tr[@sid]'):
        if len(row)<9 or not row.get('sid','').isdigit() or row[2].text_content().strip()!='完':continue
        def score(i):return re.fullmatch(r'(\d+)\s*[-:]\s*(\d+)',row[i].text_content().strip())
        final,half=score(4),score(6)
        if not final:continue
        a,b=map(int,final.groups())
        hx,ax=map(int,half.groups()) if half else (-1,-1)
        if hx>a or ax>b:hx=ax=-1
        yield dict(sid=int(row.get('sid')),hg=a,ag=b,half=[hx,ax],rank=[rank(row[i].text_content()) for i in [3,5]],
                   rc=[0,0],hcp=num(row[7].get('val')),total=num(row[8].get('val')))
def run():
    folder=W/'past-extra'
    def one(d):
        p=folder/f'{d}.gz'
        if not p.exists():
            try:
                rows=list(extract(titan.get(titan.BASE.format('Over',d))))
                if not rows:return False
                write(p,rows)
            except ValueError as e:
                if any(str(v) in str(e) for v in [401,403,429,451]):raise
                print(d,e,flush=True)
                return False
        return True
    ref=json.loads((BOT/'data/history.json').read_text())
    dates=[date.fromisoformat(ref['first_page'])+timedelta(days=i) for i in range(1260)]
    random.Random(40).shuffle(dates)
    good=0
    with ThreadPoolExecutor(3) as pool:
        for i,success in enumerate(pool.map(one,dates),1):
            good+=int(success)
            if i%150==0 or i==len(dates):print(i,good,flush=True)
    valid={r['sid']:(r['page'],r['hg'],r['ag']) for r in read(HISTORY)}
    def records():
        seen=set()
        for path in sorted(folder.glob('*.gz')):
            for r in read(path):
                sid=r['sid']
                if sid in seen or valid.get(sid)!=(path.stem,r.pop('hg'),r.pop('ag')):continue
                seen.add(sid)
                yield [sid,*r['half'],*r['rank'],*r['rc'],r['hcp'],r['total']]
        print('matched',len(seen),flush=True)
    write(D/'过往半场与赛历.gz',records())
if __name__=='__main__':run()
