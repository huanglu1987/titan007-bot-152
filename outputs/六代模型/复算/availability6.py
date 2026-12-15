"""仅归档英超比赛午报之前观测到的球队级伤病、停赛和出场成疑信息。"""
from public6 import *
import lzma
from datetime import timezone
TEAMS=dict(ARS='阿森纳',AVL='阿斯顿维拉',BOU='伯恩茅斯',BRE='布伦特福德',BHA='布莱顿',BUR='伯恩利',
    CHE='切尔西',COV='考文垂',CRY='水晶宫',EVE='埃弗顿',FUL='富勒姆',HUL='赫尔城',IPS='伊普斯维奇',
    LEE='利兹联',LIV='利物浦',MCI='曼彻斯特城',MUN='曼彻斯特联',NEW='纽卡斯尔联',NFO='诺丁汉森林',
    SUN='桑德兰',TOT='托特纳姆热刺',WHU='西汉姆联',WOL='狼队',SOU='南安普敦',LEI='莱斯特城')
REPO='Randdalf/fplcache'
def selectfiles():
    path=U/'fplfiles.json'
    if not path.exists():
        d=fetch_json('https://api.github.com/repos/'+REPO+'/git/trees/main?recursive=1',{},1.)
        save(path,{'rev':d['sha'],'paths':[q['path'] for q in d['tree'] if q['path'].endswith('.json.xz')]})
    listing=json.loads(path.read_text())
    stamps={}
    for p in listing['paths']:
        m=re.fullmatch(r'cache/(\d+)/(\d+)/(\d+)/(\d\d)(\d\d)\.json\.xz',p)
        if not m:continue
        at=datetime(*map(int,m.groups()),tzinfo=timezone.utc).astimezone(ZONE)
        stamps[at]=p
    dates=sorted({batch(r['at']) for src in [HISTORY,L/'末两日清单.gz'] for r in read(src) if r['lg']=='36' and r['at']>='2024-08-01'})
    plan=[]
    for d in dates:
        t=datetime.fromisoformat(d+' 12:00').replace(tzinfo=ZONE)
        choices=[v for v in stamps if t-timedelta(hours=40)<=v<=t-timedelta(hours=1)]
        if not choices:continue
        at=max(choices)
        plan.append(dict(batch=d,stamp=at.isoformat(),file=stamps[at],rev=listing['rev']))
    print('可用英超批次',len(plan),len(dates),plan[-1]['file'],flush=True)
    return plan
def summarize(j,t):
    names={a['id']:TEAMS.get(a['short_name']) for a in j['teams']}
    if len(names)!=20 or not all(names.values()):return {}
    total=defaultdict(lambda:[0.]*9)
    for a in j['elements']:
        key=names[a['team']]
        flag=a['status']
        if flag not in ('i','s','d','a','u'):continue
        if a.get('news_added') and datetime.fromisoformat(a['news_added'])>=t:continue
        if flag=='u':continue
        importance=min(1.,(.5+float(a.get('starts') or 0)+float(a.get('minutes') or 0)/90.)/10.)
        # 队内已使用分钟与先发次数衡量过去的参与程度，缺席成疑按当日标记折算。
        loss=1. if flag in ('i','s') else (1.-float(a.get('chance_of_playing_next_round') if a.get('chance_of_playing_next_round') is not None else 50)/100.) if flag=='d' else 0.
        front=int(a['element_type'])>=3
        v=total[key]
        for i,z in enumerate([int(flag=='i'),int(flag=='s'),int(flag=='d'),importance*loss,
                importance*loss*int(front),importance*loss*int(not front),importance,float(a.get('expected_goals') or 0)*loss,
                float(a.get('expected_goals') or 0)]):v[i]+=z
    return {k:[round(x,5) for x in v] for k,v in total.items()}
def run():
    plan=selectfiles()
    def one(r):
        pp=U/'fpl'/(r['batch']+'.gz')
        if pp.exists():return next(read(pp))
        url='https://raw.githubusercontent.com/'+REPO+'/'+r['rev']+'/'+r['file']
        for j in range(3):
            if STOP.is_set():raise RuntimeError('请求已暂停')
            try:
                with mutex:
                    t=max(time.monotonic(),clock[0]+.29);clock[0]=t
                time.sleep(max(0,t-time.monotonic()))
                resp=CLIENT.get(url)
                if resp.status_code in (401,403,429,451):
                    STOP.set();raise RuntimeError('请求已暂停 '+str(resp.status_code))
                if resp.status_code==200:
                    d=json.loads(lzma.decompress(resp.content))
                    teams=summarize(d,datetime.fromisoformat(r['stamp']))
                    z=r|dict(teams=teams,sha=hashlib.sha256(resp.content).hexdigest())
                    write(pp,[z]);return z
                if resp.status_code==404:break
            except (httpx.HTTPError,lzma.LZMAError,ValueError):pass
            time.sleep(j+1)
        return r|dict(issue='快照未读取')
    (U/'fpl').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as ex:out=list(ex.map(one,plan))
    got=[r for r in out if r.get('teams')]
    print('英超快照通过',len(got),Counter(x['batch'][:4] for x in got),flush=True)
    write(L/'午前英超出勤.gz',got)
if __name__=='__main__':run()
