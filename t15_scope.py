"""仅限 Gemini 工作范围。赛事主办地决定英国 U 系列例外。"""
import re
from unicodedata import normalize

WOMEN=re.compile(r"女|婦|妇|women|ladies|girls|femenin|feminin|féminin|frauen|(?:^|[ (\[-])w(?:[ )\]-]|$)",re.I)
FRIENDLY=re.compile(r"友谊|友誼|友赛|友賽|热身|熱身|友好赛|friendly|friendlies|amistoso|amical|testspiel|exhibition",re.I)
UNDER=re.compile(r"u(?:nder)?[\s.‐‑–—-]*\d{1,2}(?!\d)|\d{1,2}岁以下|青少年|青年队|少年队|青年組|青年组|youth|junior|梯队|juvenil|primavera|sub[ -]?\d\d",re.I)
YOUTH_LEAGUE=re.compile(r"青(?!岛|島|海)|少年|青年|超联杯|英超国际杯|premier league international cup",re.I)
UK=re.compile(r"^(?:英(?!属)|苏格兰|苏(?=青|超|甲|乙|冠|挑|联|足|杯|低|后|U)|北爱(?:尔兰)?|威尔士|威超|威杯|威青|威冠|超联杯$|england\b|english\b|scotland\b|scottish\b|wales\b|welsh\b|northern ireland\b|northern irish\b|premier league international cup$)",re.I)
def exclude(g):
    lg,h,a=(normalize('NFKC',g[k]).strip() for k in ('赛事','主队','客队'))
    if not (lg and h and a):return '身份不明'
    label=' '.join([lg,h,a])
    if WOMEN.search(label):return '女足'
    if FRIENDLY.search(label) or lg in ('国际友','球会友','F友'):return '友谊赛'
    if (UNDER.search(label) or YOUTH_LEAGUE.search(lg)) and not UK.search(lg):return '非英国或归属未明的U系列'
    return ''
