"""保留球探历史交锋以外的双方近期比赛与带时间的欧赔快照。不读本场事件、比分和技术统计。"""
import re,json
from datetime import datetime,timedelta
from zoneinfo import ZoneInfo

def previous(raw,r):
    text=raw.decode('utf-8-sig','replace')
    m=re.search(r'\bvar jsonData\s*=\s*',text)
    if not m:return []
    d=json.JSONDecoder().raw_decode(text,m.end())[0]
    if not d or str(d.get('scheduleId'))!=str(r['sid']):return []
    cutoff=datetime.fromisoformat(r['at']).replace(tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()-32*3600
    result=[]
    for side in ('homeMatches','awayMatches'):
        a=(d.get('nearMatches') or {}).get(side) or {}
        one={}
        for x in a.get('matches') or []:
            try:
                stamp=int(x['matchTime'])
                if not cutoff-360*86400<=stamp<=cutoff:continue
                sid=int(x['id'])
                if sid==r['sid']:continue
                h,v=x['homeTeam'],x['awayTeam']
                if a.get('teamId') not in (h['id'],v['id']) or h['id']==v['id']:continue
                who=int(a['teamId']==v['id'])
                score=[int(o['score']) for o in (h,v)]
                half=[int(o['halfScore']) if o.get('halfScore') is not None else -1 for o in (h,v)]
                corners=[int(o['corner']) if x.get('hasCorner') and o.get('corner') is not None else -1 for o in (h,v)]
                on=[int(o.get('shotOnTarget') or 0) for o in (h,v)]
                if min(score)<0:continue
                one[sid]=[stamp,sid,who,*score,*half,*corners,*on]
            except (ValueError,TypeError,KeyError):continue
        result.append(sorted(one.values(),reverse=True)[:12])
    return result

def asof(raw,r,data):
    if data.get('listed_time')!=r['at']:return {}
    text=raw.decode('utf-8-sig','replace')
    def lines(k):
        m=re.search(r'\bvar '+k+r'\s*=\s*(?:new )?Array\((.*?)\);',text)
        return re.findall(r'"([^"]+)"',m[1]) if m else []
    details={}
    for t in lines('gameDetail'):
        code,_,vs=t.partition('^')
        details[code]=None if code in details else vs
    noon=(datetime.fromisoformat(r['at'])-timedelta(hours=12)).strftime('%Y-%m-%d')+' 12:00'
    found={}
    for t in lines('game'):
        code,key,*_=t.split('|')
        if code not in data['eu'] or not details.get(key):continue
        try:
            seq=[]
            for token in details[key].rstrip(';').split(';'):
                vs=token.split('|')
                ts=vs[7]+'-'+vs[3]
                if ts>=noon:continue
                datetime.fromisoformat(ts)
                a=list(map(float,vs[:3]))
                if len(vs)!=8 or not (1<min(a)<=max(a)<=1000 and .93<=sum(1/x for x in a)<=1.4):raise ValueError
                seq.append(a+[ts])
            if not seq or seq[-1]!=data['eu'][code] or any(x[3]<y[3] for x,y in zip(seq,seq[1:])):continue
            if any(a[3]==seq[0][3] and a[:3]!=seq[0][:3] for a in seq[1:]):continue
            found[code]=seq[0]
        except (ValueError,IndexError):continue
    return found
