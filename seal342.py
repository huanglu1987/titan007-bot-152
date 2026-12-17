"""只发布去掉预测的赛程、历史完场字段、时间和批量校验值。"""
import base64
import gzip
import json
import hashlib
import sys
from datetime import date,timedelta
from pathlib import Path
import archive
import review342 as m

BRANCH='review342'
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'outputs/球探胜平负'))
import titan

def blob_id(b):
    return hashlib.sha1(b'blob %d\0' % len(b)+b).hexdigest()

def read(ref,name):
    obj=archive.api('/contents/'+name+'?ref='+ref)
    if obj['encoding']!='base64':
        obj=archive.api('/git/blobs/'+obj['sha'])
    b=base64.b64decode(obj['content'])
    m.require(blob_id(b)==obj['sha'],'GitHub 文件校验失败')
    return b

def filtered(rows):
    for v in rows:
        if m.allowed(v):
            yield [v[k] for k in m.KEYS]

def packday(day,raw,history,clock):
    games={i:g for i,g in m.parse(raw,day).items() if not m.exclude(g)}
    fixtures=[[games[i][k] for k in m.FIELDS] for i in sorted(games)]
    leagues={g[2] for g in fixtures}
    start=(clock-timedelta(days=365)).strftime('%Y-%m-%d %H:%M')
    stop=(clock-timedelta(hours=6)).strftime('%Y-%m-%d %H:%M')
    scores=[row for row in history if row[2] in leagues and start<=row[1]<stop and str(row[0]) not in games]
    data=dict(fixtures=fixtures,scores=scores,asof=clock.isoformat())
    result=m.isolated(data)
    sealed=m.now()
    m.require(sealed>=clock and len(result)==len(games),'盲判不完整')
    return dict(version='34.2',day=day,report_sha=m.sha(raw),sealed=sealed.isoformat(),
                data=data,digest=m.digest(result))

def publish():
    archive.verify_repo(archive.api())
    tm=m.now()
    day=(tm-timedelta(hours=12)).date()
    name=str(day)+'.json.gz'
    _,_,files=archive.state(str(day))
    if 'matches.csv' not in files:
        print('等待已发布的合格午报或当日无比赛',day)
        return
    raw=read('reports',str(day)+'/matches.csv')
    m.require(blob_id(raw)==files['matches.csv'],'午报变动')
    try:head=archive.api('/git/ref/heads/'+BRANCH)['object']['sha']
    except RuntimeError as e:
        if not str(e).endswith('404'):raise
        head=None
    base=archive.api('/git/commits/'+head)['tree']['sha'] if head else None
    entries=archive.tree(base) if base else {}
    if name in entries:
        old=json.loads(gzip.decompress(read(head,name)))
        m.require(old['report_sha']==m.sha(raw),'午报不符')
        m.reproduce(old)
        print('已有首份封存，复算通过',day,old['sealed'],old['digest'])
        return
    # 只增补基础历史之后最近365天的完场数据，缺少整日时不伪造封存。
    prior=json.loads(gzip.decompress(read(head,'finished.gz'))) if 'finished.gz' in entries else {}
    start=max(date(2026,12,12),day-timedelta(days=366))
    recent={}
    for j in range((day-start).days):
        d=start+timedelta(days=j)
        key=str(d)
        if key not in prior or (day.isoformat()=='2026-12-18' and key<='2026-12-16'):
            prior[key]=list(filtered(titan.calendar(d,True)))
        recent[key]=prior[key]
    def history():
        with gzip.open(ROOT/'outputs/球探胜平负/data/history.jsonl.gz') as f:
            for line in f:
                v=json.loads(line)
                if v['at']>=str(start-timedelta(days=366)):
                    yield from filtered([v])
        for rows in recent.values():yield from rows
    pack=packday(str(day),raw,history(),tm)
    blobs=[]
    for path,obj in [(name,pack),('finished.gz',recent)]:
        content=base64.b64encode(gzip.compress(m.encode(obj),mtime=0)).decode()
        blob=archive.api('/git/blobs','POST',dict(content=content,encoding='base64'))
        blobs.append(dict(path=path,mode='100644',type='blob',sha=blob['sha']))
    root=archive.api('/git/trees','POST',dict(tree=blobs,**({'base_tree':base} if base else {})))['sha']
    commit=archive.api('/git/commits','POST',dict(message='34.2 赛前输入及整批校验 '+str(day),tree=root,
                                                parents=[head] if head else []))
    if head:archive.api('/git/refs/heads/'+BRANCH,'PATCH',dict(sha=commit['sha'],force=False))
    else:archive.api('/git/refs','POST',dict(ref='refs/heads/'+BRANCH,sha=commit['sha']))
    saved=json.loads(gzip.decompress(read(BRANCH,name)))
    m.require(saved==pack,'回读失败')
    m.reproduce(saved)
    print('首次隔离封存与回读一致',day,len(pack['data']['fixtures']),len(pack['data']['scores']),pack['sealed'],pack['digest'])

if __name__=='__main__':publish()
