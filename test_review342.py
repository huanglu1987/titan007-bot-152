import unittest
from unittest.mock import patch
import review342 as m

DAY='2026-12-18'
T=m.bj(DAY+' 21:40')
NOW=T+m.timedelta(minutes=10)
GAME=dict(zip(m.FIELDS,['123',DAY+' 22:30','甲','主队甲','客队乙']))
GAME.update({'赛事编号':'36','预测时间(北京)':DAY+' 11:50','首选':'主胜'})
DATA=dict(asof=T.isoformat(),fixtures=[[GAME[k] for k in m.FIELDS]],scores=[
    [n,f'2026-11-{n//2+1:02} 16:00','甲','主队甲','客队乙',0,2] for n in range(40)])
PACK=dict(day=DAY,sealed=T.isoformat(),data=DATA,digest=m.digest(m.blind(DATA)))
EV=dict(independent=True,independence='俱乐部公告与记者现场独立采写',first='俱乐部确认主力后卫停赛',
    second='记者确认替补后卫缺训',cause='主队两名后卫无法出战，客队反击优势增加',caveat='客队连续出战体能存疑',
    fact='123§新闻§home vs away§主队后卫停赛及受伤缺阵§2026-12-18§https://club.example/info§2026-12-18§https://press.example/away',
    review='123§主胜§客胜§D§客队反击优势增加',times=[(T+m.timedelta(minutes=n)).isoformat() for n in [1,2,3]])
EV['urls']=EV['fact'].split('§')[5::2]

class Checks(unittest.TestCase):
    def test_isolation(self):
        self.assertEqual(m.reproduce(PACK)['123']['pick'],'客胜')
        with self.assertRaises(ValueError):m.blind(dict(DATA,odds=1.2))
        with self.assertRaises(ValueError):m.blind(dict(DATA,fixtures=[DATA['fixtures'][0]+['主胜']]))
        with self.assertRaises(ValueError):m.reproduce(dict(PACK,digest='bad'))

    def test_both(self):
        with patch.object(m,'now',return_value=NOW),patch.object(m,'live',return_value=True):
            for slot in ('night','noon'):
                msg=m.check(PACK,{'123':GAME},slot,EV,NOW)['message']
                self.assertIn('主胜 → 34.2 建议 客胜',msg)
                self.assertIn(EV['cause'],msg)
        with patch.object(m,'live',return_value=False),self.assertRaises(ValueError):
            m.check(PACK,{'123':GAME},'night',EV,NOW)

    def test_blocks(self):
        for ev in [dict(EV,review=EV['review'].replace('D','C')),dict(EV,independent=False),
                   dict(EV,times=[T.isoformat()]*3),dict(EV,review=EV['review'].replace('客胜','平局')),
                   dict(EV,fact=EV['fact'].replace('新闻','战绩')),dict(EV,urls=[]),
                   dict(EV,fact=EV['fact'].replace('press','club'),urls=['https://club.example/info','https://club.example/away'])]:
            with self.assertRaises(ValueError):m.check(PACK,{'123':GAME},'night',ev,NOW)
        for label in ['','99999','unknown']:
            with self.assertRaises(ValueError):
                m.check(PACK,{'123':dict(GAME,赛事编号=label)},'night',EV,NOW)
        self.assertFalse(m.exclude(dict(GAME,赛事='英U21')))
        self.assertFalse(m.window(DAY,'night',GAME,m.bj(DAY+' 22:28')))
        self.assertFalse(m.window(DAY,'night',GAME,m.bj(DAY+' 20:59')))
        self.assertTrue(m.window(DAY,'night',dict(GAME,**{m.DATE:'2026-12-19 10:10'}),NOW))
