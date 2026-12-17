import unittest
import t15 as t
from unittest.mock import patch

class TestMonitor(unittest.TestCase):
    def test_day_windows(self):
        at=t.bj('2026-12-17 12:00')
        rows={str(i):{'at':(at+i*t.M).strftime('%Y-%m-%d %H:%M')} for i in (4,16,272,278,1439)}
        groups,more=t.plan(rows,at,260*t.M)
        self.assertTrue(more)
        self.assertEqual([(k[2],list(g)) for k,g in groups.items()],
                         [(16,['16']),(8,['16']),(16,['272'])])
        for lead in (16,8):
            for i in (16,272,278,1439):
                self.assertTrue(any((at+(i-lead)*t.M,at+i*t.M,lead) in t.plan(rows,at+h*t.M,260*t.M)[0]
                                    for h in range(0,1440,258)))
        self.assertFalse(t.plan(rows,at+1400*t.M,260*t.M)[1])

    def test_review_scope(self):
        g = dict(lg='36',opening=dict.fromkeys('12345'),league='英青杯',home='甲U18',away='乙U18')
        self.assertTrue(t.reviewable(g))
        self.assertFalse(t.reviewable(dict(g,lg='99999')))
        self.assertFalse(t.reviewable(dict(g,opening=dict.fromkeys('1234'))))

    def test_consensus(self):
        a = {str(k):[1.8,3.6,4.5] for k in range(5)}
        f = {k:[2.7,3.3,2.55] if int(k)<3 else v for k,v in a.items()}
        self.assertFalse(t.detect(a,f,{},'主胜'))
        f['3'] = f['0']
        kinds = {x['reason'] for x in t.detect(a,f,{},'主胜')}
        self.assertTrue({'首选转弱','热门易位'} <= kinds)
        self.assertFalse(t.detect(a,{'0':f['0'],'1':f['1']},{},'主胜'))
        self.assertIn('平局升温', [x['reason'] for x in t.detect(a,{k:[2,2.8,5] for k in a},{},'主胜')])

    def test_timing(self):
        r = dict(at='2026-12-17 18:00',sid=112233,opening={'281':[2,3.5,4]})
        raw = ('var ScheduleID=112233;var MatchTime="2026,12-1,17,10,00,00";'
               'var game=Array("281|99|a|2|3.5|4|0|0|0|0|2.5|3|3");'
               'var gameDetail=Array("99^2.5|3|3|12-17 17:40||||2026;2|3.5|4|12-17 17:00||||2026;");').encode()
        at = t.bj(r['at'])
        fresh,prior = t.parse(raw,r,at-15*t.M)
        self.assertEqual(prior,r['opening'])
        self.assertEqual(fresh['281'][:3],[2.5,3,3])
        for when in (b'17:46',b'15:30'):
            bad = raw.replace(b'17:40',when).replace(b'17:00',b'15:00')
            self.assertEqual(t.parse(bad,r,at-15*t.M)[0],{})
        with self.assertRaises(ValueError):
            t.parse(raw,r,at)
        with self.assertRaises(ValueError):
            t.parse(raw,dict(r,sid=112234),at-15*t.M)

    def test_no_overwrite(self):
        at = t.now()+15*t.M
        with patch.object(t,'state',return_value=('x','y',{'a':{}})), patch.object(t.archive,'api') as write:
            t.publish('2026-12-17',{'a':{'at':at.strftime('%Y-%m-%d %H:%M')},
                                    'b':{'at':t.now().strftime('%Y-%m-%d %H:%M')}})
            write.assert_not_called()

    def test_last_minutes(self):
        at = t.bj('2026-12-17 18:00')
        initial = {k:[2.0,3.4,3.6] for k in '12345'}
        first = dict(at='2026-12-17 18:00', seen=(at-16*t.M).isoformat(), flags=[],
                     fresh={k:[1.9,3.6,4] for k in initial})
        self.assertTrue(t.can_extend(first,at-8*t.M))
        self.assertFalse(t.can_extend(dict(first,flags=['alert']),at-8*t.M))
        self.assertFalse(t.can_extend(dict(first,first={}),at-8*t.M))
        self.assertFalse(t.can_extend(first,at-4*t.M))
        self.assertFalse(t.detect(initial,initial,{},'主胜'))
        self.assertIn('首轮临场',[f['base'] for f in t.detect(initial,initial,{},'主胜',first)])

if __name__ == '__main__':
    unittest.main()
