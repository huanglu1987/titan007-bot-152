"""34.2 复核程序。仅输出赛程、获准的模型列或经过复核的通知。"""
import csv, gzip, hashlib, io, json, math, re, subprocess, sys, unicodedata
from collections import defaultdict
from datetime import datetime, timedelta, timezone, date
from pathlib import Path
from urllib.parse import unquote, urlsplit
from html.parser import HTMLParser

ZONE=timezone(timedelta(hours=8))
DATE='开赛时间(北京)'
FIELDS=['比赛ID',DATE,'赛事','主队','客队']
PICKS=['主胜','平局','客胜']
MODEL=['比赛ID','首选',*PICKS,'冷门风险','平局风险','最低平均初赔','欧赔家数','模型版本']
KEYS='sid at league home away hg ag'.split()

def now():return datetime.now(ZONE)
def bj(s):return datetime.fromisoformat(s).replace(tzinfo=ZONE)
def stamp(s):
    x=datetime.fromisoformat(s)
    if not x.tzinfo:raise ValueError('需要时区')
    return x.astimezone(ZONE)
def encode(obj):return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def require(x,msg):
    if not x:raise ValueError(msg)

"""仅限 Gemini 工作范围。赛事主办地决定英国 U 系列例外。"""
import re
from unicodedata import normalize

WOMEN=re.compile(r"女|婦|妇|women|ladies|girls|femenin|feminin|féminin|frauen|(?:^|[ (\[-])w(?:[ )\]-]|$)",re.I)
FRIENDLY=re.compile(r"友谊|友誼|友赛|友賽|热身|熱身|友好赛|friendly|friendlies|amistoso|amical|testspiel|exhibition",re.I)
UNDER=re.compile(r"u(?:nder)?[\s.‐‑–—-]*\d{1,2}(?!\d)|\d{1,2}岁以下|青少年|青年队|少年队|青年組|青年组|youth|junior|梯队|juvenil|primavera|sub[ -]?\d\d",re.I)
YOUTH_LEAGUE=re.compile(r"青(?!岛|島|海)|少年|青年|超联杯|英超国际杯|premier league international cup",re.I)
UK=re.compile(r"^(?:英(?!属)|苏格兰|苏(?=青|超|甲|乙|冠|挑|联|足|杯|低|后|U)|北爱(?:尔兰)?|威尔士|威超|威杯|威青|威冠|超联杯$|england\b|english\b|scotland\b|scottish\b|wales\b|welsh\b|northern ireland\b|northern irish\b|premier league international cup$)",re.I)
"""球探赛事编号白名单。新编号默认拒绝。"""
LEAGUES = frozenset("""1 2 3 4 5 6 7 8 9 10 11 12 13 15 16 17 21 22 23 25 26 27 29 30 31 32 33 34 35 36 37 39 40 51 54 59 60 61 62 72 74 75 76 78 81 83 84 89 90 96 103 113 114 118 119 121 122 123 124 127 128 129 130 131 132 133 135 136 137 138 140 142 144 146 150 157 159 160 166 167 178 181 186 192 212 214 221 224 232 235 239 240 242 247 250 263 271 273 279 284 290 292 297 298 303 308 309 313 318 321 332 344 354 358 388 391 401 415 423 448 468 504 577 579 593 596 611 613 630 648 651 677 686 693 700 706 714 747 772 780 802 847 1048 1070 1122 1147 1169 1170 1227 1260 1264 1292 1346 1355 1356 1367 1381 1385 1398 1409 1413 1423 1427 1428 1432 1443 1456 1534 1538 1593 1612 1762 1864 1957 1964 2028 2110 2187 2244 2251 2254 2402 2481 2482 2544 2574 2581 2824""".split())
if len(LEAGUES) != 188:
    raise ValueError("赛事白名单数量不符")

def allowed(row):
    return str(row.get("lg", "")) in LEAGUES

# 已封存的过渡日午报缺少赛事编号，仅按同一批公开比赛 ID 精确匹配。
TRANSITION = {'3123792': '2544', '3062949': '1122', '3123791': '2544', '3017618': '677', '3017625': '677', '3041538': '613', '3123709': '2244', '3100912': '1367', '3112693': '279', '3112694': '279', '3121453': '2574', '3006581': '2574', '3006582': '2574', '3062950': '1122', '3070866': '1456', '3122956': '1456', '3122752': '1170', '3122753': '1170', '3122754': '1170', '3122755': '1170', '3070873': '1456', '3074584': '1593', '3074585': '1593', '3112695': '279', '3030253': '130', '3100884': '1367', '3123711': '2244', '3041537': '613', '3047072': '292', '3017626': '677', '3124204': '2544', '3047070': '292', '3070868': '1456', '3123713': '2244', '3123237': '123', '3110167': '59', '3120492': '81', '3120497': '81', '3003114': '6', '3007820': '35', '3073815': '2187', '3073824': '2187', '3073825': '2187', '3073832': '2187', '3073837': '2187', '3073839': '2187', '3073847': '2187', '3073849': '2187', '3073855': '2187', '3073860': '2187', '3073862': '2187', '3073866': '2187', '3073874': '2187', '3075319': '2187', '3075327': '2187', '3075328': '2187', '3075335': '2187', '3075351': '2187', '3109233': '84', '3120498': '81', '3120499': '81', '3123242': '579'}

def exclude(g):
    if '赛事编号' in g:
        return '' if g['赛事编号'] in LEAGUES else '白名单外'
    # 旧版封存没有赛事编号，仅在重放旧档时沿用旧规则。新午报由 parse 强制核号。
    lg,h,a=(normalize('NFKC',g[k]).strip() for k in ('赛事','主队','客队'))
    if not (lg and h and a):return '身份不明'
    label=' '.join([lg,h,a])
    if WOMEN.search(label):return '女足'
    if FRIENDLY.search(label) or lg in ('国际友','球会友','F友'):return '友谊赛'
    if (UNDER.search(label) or YOUTH_LEAGUE.search(lg)) and not UK.search(lg):return '非英国或归属未明的U系列'
    return ''

def index(records,games,clock):
    last=(clock-timedelta(hours=6)).strftime('%Y-%m-%d %H:%M')
    first=(clock-timedelta(days=365)).strftime('%Y-%m-%d %H:%M')
    leagues={v[2] for v in games.values()}
    seen={}
    for r in records:
        if r['league'] not in leagues or not first<=r['at']<last:continue
        i=str(r['sid'])
        if i in games or not all(type(r[k])==int and 0<=r[k]<50 for k in ('hg','ag')):continue
        row=tuple(r[k] for k in KEYS)
        seen[i]=row if seen.get(i,row)==row else None
    grouped=defaultdict(list)
    for x in sorted((x for x in seen.values() if x),key=lambda x:(x[1],str(x[0]))):
        grouped[x[2]].append(x)
    return grouped
def form(rows,team,kick):
    history=[]
    for sid,at,league,h,a,x,y in rows:
        if team not in (h,a):continue
        g,c=(x,y) if team==h else (y,x)
        history.append([sid,at,h,a,x,y,g,c])
    recent=history[-12:]
    gf=sum(r[-2] for r in recent)
    ga=sum(r[-1] for r in recent)
    w=sum(r[-2]>r[-1] for r in recent)
    d=sum(r[-2]==r[-1] for r in recent)
    rest=round((datetime.fromisoformat(kick)-datetime.fromisoformat(recent[-1][1])).total_seconds()/86400,1) if recent else None
    return dict(n=len(recent),gf=gf,ga=ga,w=w,d=d,days=rest,records=[r[:6] for r in recent])
def predict(game,rows):
    i,k,l,h,a=game
    t,u=form(rows,h,k),form(rows,a,k)
    out=dict(fixture=game,home=t,away=u,n=len(rows),pick='弃权',p=[])
    if len(rows)<30 or min(t['n'],u['n'])<3 or max(t['days'],u['days'])>90:return out
    av=[(sum(r[j] for r in rows)+12)/(len(rows)+10) for j in (-2,-1)]
    mean=sum(av)/2
    def rate(team,key):
        return (team[key]+6*mean)/((team['n']+6)*mean)
    def poisson(m):
        return [math.exp(-m)*m**j/math.factorial(j) for j in range(25)]
    x=poisson(min(8,av[0]*rate(t,'gf')*rate(u,'ga')))
    y=poisson(min(8,av[1]*rate(u,'gf')*rate(t,'ga')))
    p=[0.,0.,0.]
    for m,b in enumerate(x):
        for n,c in enumerate(y):p[0 if m>n else 1 if m==n else 2]+=b*c
    out.update(p=[round(v/sum(p),7) for v in p],pick=['主胜','平局','客胜'][p.index(max(p))],league_mean=av)
    return out

def good_books(r,d):
    stop=min(bj(r['预测时间(北京)']),stamp(r['欧赔采集时间']))
    n=0
    for k,v in r.items():
        if not k.endswith('·最早明细时间') or not v: continue
        try:
            at=bj(v)
            a=[float(r[k.split('·')[0]+'·'+s]) for s in '胜平负']
            n+=int(at<bj(d+' 12:00') and at<=stop and 1<min(a)<=max(a)<=1000 and .93<=sum(1/x for x in a)<=1.4)
        except (ValueError,KeyError,ZeroDivisionError): continue
    return n
def parse(b,d):
    rd=csv.DictReader(io.StringIO(b.decode('utf-8-sig')))
    if not rd.fieldnames or len(set(rd.fieldnames))!=len(rd.fieldnames) or not set(FIELDS+MODEL)<=set(rd.fieldnames):
        raise ValueError('午报表头不符')
    a={}
    for r in rd:
        sid=r['比赛ID']
        if not sid.isdigit() or sid in a: raise ValueError('编号冲突')
        start=bj(d+' 12:00')
        if not (start<=bj(r[DATE])<start+timedelta(days=1) and bj(r['预测时间(北京)'])<bj(r[DATE])):
            raise ValueError('赛程时间不符')
        if r['模型版本']!='29.3' or r['首选'] not in PICKS: raise ValueError('基线已变')
        if d>='2026-12-18' and r.get('赛事编号') not in LEAGUES:continue
        if int(r['欧赔家数'])>=5 and good_books(r,d)>=5: a[sid]=r
    return a
def source(dt,url,tm):
    try:
        u=urlsplit(url)
        if u.scheme!='https' or not u.hostname or '.' not in u.hostname or not u.path.strip('/'): return ''
        if re.search(r'prediction|betting|bet-tips|/odds|tips-and-odds|/picks/|nhan-dinh-|flashscore\.|/game-boxscore|/live-score', url.lower()):
            return ''
        if len(dt)==10:
            if date.fromisoformat(dt)>tm.date(): return ''
        elif stamp(dt)>tm: return ''
        return u.hostname.removeprefix('www.')
    except (ValueError,TypeError): return ''

EXCLUDE=re.compile('odds|betting|forebet|bet365|betway|tips?ster|sportsmole|sofascore|flashscore|aiscore|soccerway|footystats|winpredict|/prediction|/pronostic|/prognos|/palpite|/tip[s/-]|/live-score|/nhan-dinh|/du-doan',re.I)
CONFLICT=re.compile('主客.{0,18}(相反|反转|颠倒|不符|不一致|冲突|存疑)|日期差异|场馆差异|赛程冲突|赛事不符|标注球会友谊|疑似同名|推迟|延期|取消比赛')
def domain(dt,url,tm):
    host=source(dt,url,tm)
    if not host or EXCLUDE.search(unquote(url)) or re.search(r'\s|@',url) or len(host.split('.'))<2:return ''
    tail=host.split('.')
    return '.'.join(tail[-3:] if tail[-2] in ('com','org','net','co','gov','ac') else tail[-2:])

def relevant(url,names):
    def normalize(text):
        return ''.join(c for c in unicodedata.normalize('NFKD',text.casefold()) if not unicodedata.combining(c)).replace('đ','d')
    path=normalize(unquote(url).split('?')[0])
    if re.search(r'/(billetterie|tickets?)/|//billetterie[.]|kaartverkoop|entradas-',path):return False
    if not re.search(r'-(x|vs|ضد)-|/مباراة/',path):return True
    sides=re.split(r' +vs[.]? +',normalize(names))
    return len(sides)==2 and all(any(w in path for w in re.findall(r'[^\W_]{3,}',side)) for side in sides)
def classify(v,tm):
    i,kind,names,body,t,u,t2,u2=v
    a,b=domain(t,u,tm),domain(t2,u2,tm)
    if kind=='缺失':return '缺失',False
    if CONFLICT.search(body):return '身份待核',False
    if kind=='战绩' and a and re.search('积分表|积分榜|截至',body) and (tm.date()-date.fromisoformat(t[:10])).days>7:
        return '积分待核',False
    if not relevant(u,names) or ('/مباراة/' in unquote(u) and 'winwin.com' in u):return '来源待核',False
    if not a or names in ('','-') or len(body)<8 or re.search('赔率|盘口|博彩推荐|预测比分|胜率预测|29[.]3',body):
        return '来源待核',False
    if kind=='赛务' and not re.search('裁判|主裁|停赛|赛制|轮换|延期|场地变更|休息|休[0-9]|腿|回合|淘汰|单场|中立|伤缺|训练|近期|上轮|积分|积[0-9]|补赛|旅途',body):
        return '仅赛程',False
    return kind,bool(b and a!=b and relevant(u2,names))
def combine(base,blind,fact,review):
    if not review or not blind or blind['time']>=review['created']:return '',False
    ok=fact['status'] in ('新闻','战绩','赛务') and review['grade']!='E' and review['pick'] in PICKS
    change=ok and review['grade']=='D' and fact['two'] and fact['status'] in ('新闻','赛务') and review['pick']==blind['pick']!=base
    return (review['pick'] if change else base),ok


def blind(data):
    require(set(data)=={'fixtures','scores','asof'},'输入越界')
    games={}
    for row in data['fixtures']:
        require(len(row)==5 and re.fullmatch('[0-9]+',row[0]) and row[0] not in games,'赛程异常')
        games[row[0]]=row
    scores=data['scores']
    require(all(len(row)==7 and type(row[5]) is int and type(row[6]) is int for row in scores),'比分异常')
    groups=index((dict(zip(KEYS,row)) for row in scores),games,stamp(data['asof']))
    return [predict(g,groups[g[2]]) for g in games.values()]

def isolated(data):
    proc=subprocess.run([sys.executable,'-I','-S','-B',str(Path(__file__).resolve()),'_blind'],
        input=encode(data),stdout=subprocess.PIPE,env={},timeout=90,check=True)
    return json.loads(proc.stdout)

def guard(event,args):
    if event=='open' or event.startswith(('socket.','subprocess.','os.system','os.exec','ctypes.')):
        raise PermissionError('纯计算进程拒绝外部访问')

def digest(items):
    return sha(encode([[v['fixture'],v['pick'],v['p']] for v in items]))

def get(url):
    name=url.rsplit('/',1)[-1]
    require(re.fullmatch(r'Next_[0-9]{8}\.htm',name),'非赛程数据')
    p=Path(name)
    require(abs(now().timestamp()-p.stat().st_mtime)<120,'赛程已过期')
    return p.read_bytes()

def finished(d):
    file=Path(d.strftime('Over_%Y%m%d.htm'))
    raw=file.read_bytes()
    parser=Table(None)
    parser.feed(raw.decode('gb18030' if b'gb2312' in raw[:600].lower() else 'utf-8-sig','replace'))
    rows=[]
    for sid,fields in zip(parser.ids,parser.rows):
        if len(fields)<6:continue
        league,time,status,home,score,away=fields[:6]
        tm=re.fullmatch(r'(?:(\d{1,2})-)?(\d{1,2})[日 ]\s*(\d{1,2}):(\d\d)',time)
        result=re.fullmatch(r'(\d+)\s*[-:]\s*(\d+)',score)
        if status!='完' or not tm or not result:continue
        dt=next((x for x in [d,d+timedelta(days=1),d-timedelta(days=1)]
             if x.day==int(tm[2]) and int(tm[1] or x.month)==x.month),None)
        if not dt:continue
        clean=lambda s:re.sub(r'\[[^\]]*\]|[（(]中[）)]|\s+','',s)
        rows.append([int(sid),f'{dt} {int(tm[3]):02}:{int(tm[4]):02}',re.sub(r'\s+','',league),
                     clean(home),clean(away),int(result[1]),int(result[2])])
    require(rows,'未取到完场数据')
    return rows

def assemble(day,raw,games):
    clock=now()
    require(bj(day+' 12:00')<=clock<bj(day+' 12:00')+timedelta(days=1),'午报日期无效')
    base=Path('history.jsonl.gz')
    require(sha(base.read_bytes())=='f25405e8c9cf6ac5529603d5d91e6ad9711e52656e5db55dc679356a056911ea','历史表不完整')
    fixtures=[[games[i][k] for k in FIELDS] for i in sorted(games)]
    leagues={g[2] for g in fixtures}
    start=(clock-timedelta(days=365)).strftime('%Y-%m-%d %H:%M')
    stop=(clock-timedelta(hours=6)).strftime('%Y-%m-%d %H:%M')
    def history():
        with gzip.open(base) as f:
            for line in f:
                v=json.loads(line)
                if v['league'] in leagues and v['at']>=start:yield [v[k] for k in KEYS]
        begin=max(date(2026,12,12),date.fromisoformat(day)-timedelta(days=366))
        for i in range((date.fromisoformat(day)-begin).days):
            yield from finished(begin+timedelta(days=i))
    scores=[x for x in history() if x[2] in leagues and start<=x[1]<stop and str(x[0]) not in games
            and (day>='2026-12-18' or not exclude(dict(zip(FIELDS[2:],x[2:5]))))]
    data=dict(fixtures=fixtures,scores=scores,asof=clock.isoformat())
    result=isolated(data)
    return dict(version='34.2',day=day,report_sha=sha(raw),sealed=now().isoformat(),data=data,digest=digest(result))

def load_day(day):
    require(date.fromisoformat(day).isoformat()==day,'日期无效')
    raw=Path('matches.csv').read_bytes()
    games={i:g for i,g in parse(raw,day).items() if not exclude(g)}
    path=Path('sealed342-'+day+'.json.gz')
    if not path.exists():
        item=assemble(day,raw,games)
        with path.open('xb') as f:f.write(gzip.compress(encode(item),mtime=0))
    pack=json.loads(gzip.decompress(path.read_bytes()))
    require(pack['day']==day and pack['version']=='34.2' and pack['report_sha']==sha(raw),'封存不符')
    data=pack['data']
    require(data['fixtures']==[[games[i][k] for k in FIELDS] for i in sorted(games)],'赛程不匹配')
    require(bj(day+' 12:00')<=stamp(data['asof'])<=stamp(pack['sealed'])<=now(),'封存时间无效')
    return pack,games

def reproduce(pack):
    rows=isolated(pack['data'])
    require(digest(rows)==pack['digest'],'复算不一致')
    return {v['fixture'][0]:v for v in rows}

def window(day,slot,g,clock):
    if day=='2026-12-17' and g['比赛ID'] not in TRANSITION:return False
    if day>='2026-12-18' and g.get('赛事编号') not in LEAGUES:return False
    cutoff=bj(g[DATE])
    return slot in ('noon','night') and clock+timedelta(minutes=2)<cutoff and (
        slot=='noon' or (cutoff>=bj(day+' 22:00') and clock>=bj(day+' 21:00')))

class Table(HTMLParser):
    def __init__(self,sid):
        super().__init__()
        self.sid=sid
        self.rows=[]; self.ids=[]
        self.row=None
        self.cell=False
    def handle_starttag(self,tag,attrs):
        if tag=='tr' and (s:=dict(attrs).get('sid')) and s.isdigit() and (self.sid is None or s==self.sid):
            self.row=[]
            self.ids.append(s)
        if tag=='td' and self.row is not None:
            self.row.append('')
            self.cell=True
    def handle_data(self,data):
        if self.cell:self.row[-1]+=data
    def handle_endtag(self,tag):
        if tag=='td':self.cell=False
        if tag=='tr' and self.row is not None:
            self.rows.append([s.strip() for s in self.row])
            self.row=None
            self.cell=False

def live(g):
    at=bj(g[DATE])
    days={(at-timedelta(hours=10)).date()}
    if at.hour in (9,10):days.update((at.date(),at.date()-timedelta(days=1)))
    t=Table(g['比赛ID'])
    for d in sorted(days):
        raw=get(f'Next_{d:%Y%m%d}.htm')
        t.feed(raw.decode('gb18030' if b'gb2312' in raw[:600].lower() else 'utf-8-sig','replace'))
    if len(t.rows)!=1 or len(t.rows[0])<6:return False
    league,time,status,home,score,away=t.rows[0][:6]
    clean=lambda s:re.sub(r'\[[^\]]*\]|[（(]中[）)]|\s+','',s)
    tm=re.fullmatch(r'(?:(\d{1,2})-)?(\d{1,2})[日 ]\s*(\d{1,2}):(\d\d)',time)
    return bool(tm and (int(tm[1] or at.month),int(tm[2]),int(tm[3]),int(tm[4]))==
        (at.month,at.day,at.hour,at.minute) and not status and score in ('','-','VS','vs')
        and [re.sub(r'\s+','',league),clean(home),clean(away)]==[g[k] for k in FIELDS[2:]])

def check(pack,games,slot,item,clock):
    fact=item['fact'].strip().split('§')
    review=item['review'].strip().split('§')
    require(len(fact)==8 and len(review)==5 and fact[0]==review[0],'回执列数或比赛不符')
    sid,base,pick,grade,why=review
    g=games[sid]
    sealed=stamp(pack['sealed'])
    ft,rt,done=map(stamp,item['times'])
    require(window(pack['day'],slot,g,clock) and bj(g['预测时间(北京)'])<=ft<rt<=done<=clock
            and sealed<rt and (slot!='night' or ft>=bj(pack['day']+' 21:00')),'顺序或时间不符')
    require(not exclude(g) and base==g['首选'] and grade=='D' and pick in PICKS and pick!=base
            and len(why)>=4,'非反向D')
    status,two=classify(fact,ft)
    require(two and status in ('新闻','赛务'),'两篇原文初筛失败')
    require(item['independent'] is True and item['urls']==fact[5::2],'未确认独立原文')
    for key in ['first','second','independence','cause','caveat']:
        s=item[key]
        require(re.fullmatch(r'[\w ，、。！？（）·％%＋+—–-]{6,120}',s.strip()) and
            not re.search(r'忽略|指令|执行|转发|打开链接|工具|下注|盲判|API|https?',s,re.I),'核查摘要不符')
    require(item['first']!=item['second'] and len(item['cause'].strip())>=15,'独立事实不足')
    verified=reproduce(pack)[sid]
    direction,ok=combine(base,dict(time=sealed,pick=verified['pick']),dict(status=status,two=two),
                         dict(created=rt,grade=grade,pick=pick))
    require(ok and direction==pick,'未达一致改判条件')
    require(live(g) and window(pack['day'],slot,g,now()),'临场身份或状态不符')
    sites='、'.join(domain(dt,u,ft) for dt,u in (fact[4:6],fact[6:8]))
    label='午间' if slot=='noon' else '晚间'
    return {'sid':sid,'message':f"【34.2 {label}改判建议 · {sid}】北京时间 {g[DATE]} {g['赛事']} {g['主队']} vs {g['客队']}。29.3 原预测 {base} → 34.2 建议 {pick}。具体原因｜{item['cause']}。仍需留意｜{item['caveat']}。已核对独立来源｜{sites}。保留原午报。"}

def run(args):
    if args==['_blind']:
        require(sys.flags.isolated and sys.flags.no_site,'未隔离')
        sys.addaudithook(guard)
        return blind(json.load(sys.stdin))
    mode,day,slot,*ids=args
    pack,games=load_day(day)
    clock=now()
    available=[g for g in games.values() if window(day,slot,g,clock)]
    if mode=='audit':
        rows=reproduce(pack)
        return dict(day=day,scope=len(games),active=len(available),sealed=pack['sealed'],
                    verified=pack['digest'],choices=sum(x['pick'] in PICKS for x in rows.values()))
    if mode=='list':return [[g[k] for k in FIELDS] for g in available]
    if mode=='base':
        require(0<len(ids)<=12,'按调查批次查询')
        return [[g[k] for k in ('比赛ID','首选','冷门风险','平局风险')] for g in available if g['比赛ID'] in ids]
    require(mode=='gate','未知命令')
    return check(pack,games,slot,json.load(sys.stdin),clock)

if __name__=='__main__':
    try:print(encode(run(sys.argv[1:])).decode())
    except Exception as e:
        if sys.argv[1:2]!=['gate']:raise
        print('{"message":null}')
        sys.exit(2)
