from datetime import date,datetime
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import unittest

import archive
import cloud


DAY=date(2026,12,29)


def manifest():
    matches=[]
    for number in range(1,15):
        choices=['3','1','0'] if number in (7,10) else ['3','1'] if number in (1,8,14) else ['3']
        matches.append(dict(number=number,league='英超',home=f'主队{number}',away=f'客队{number}',day='2026-12-30',sid=number,
                            kickoff='2026-12-30 03:30',forecast_at='2026-12-29 11:40',probabilities=['50.0%','25.0%','25.0%'],first='主胜',choices=choices))
    issue=dict(number='26190',opening='2026-12-27 20:00',closing='2026-12-29 22:00',drawing='2026-12-31',
               source='https://www.sporttery.cn/ctzc/zcgg/20261222/10057465.html',state='complete',matches=matches,notes=[],lines=72,cost=144)
    return dict(schema=1,date=str(DAY),state='complete',source='https://www.sporttery.cn/ctzc/zcgg/',model='均衡版',budget=150,
                generated='2026-12-29T12:10:00',issues=[issue],notes=[])


class LotteryArchive(unittest.TestCase):
    def test_complete_manifest_and_budget(self):
        data=manifest();self.assertEqual(archive.validate_lottery(DAY,data)['issues'][0]['cost'],144)
        for mutate in (lambda x:x['issues'][0].update(cost=146),
                       lambda x:x['issues'][0]['matches'][0].update(choices=['1']),
                       lambda x:x['issues'][0]['matches'][0].update(forecast_at='2026-12-30 04:00')):
            bad=deepcopy(data);mutate(bad)
            with self.assertRaises(ValueError):archive.validate_lottery(DAY,bad)

    def test_append_keeps_existing_match_data_and_no_extra_pipe_rows(self):
        files={'README.md':'# 午报\n|比赛|\n|---|\n|甲|\n','status.json':json.dumps({'date':str(DAY),'matches':1}),'matches.csv':'original'}
        new=archive.append_lottery(DAY,files,json.dumps(manifest(),ensure_ascii=False))
        self.assertEqual(new['matches.csv'],'original');self.assertEqual(json.loads(new['status.json'])['matches'],1)
        self.assertEqual(sum(line.startswith('|') for line in new['README.md'].splitlines()),3)
        self.assertIn('72注 · 合计¥144',new['README.md'])
        twice=archive.append_lottery(DAY,new,new['lottery14.json']);self.assertEqual(twice['README.md'].count(archive.LOTTERY_BEGIN),1)

    def test_no_issue_has_no_visible_appendix(self):
        data=manifest();data.update(state='no_issue',issues=[])
        self.assertEqual(archive.lottery_section(archive.validate_lottery(DAY,data)),'')
        with TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'每日午报';folder.mkdir();other=root/'14场胜负彩';other.mkdir()
            (other/f'{DAY}.json').write_text(json.dumps(data),encoding='utf-8')
            self.assertIn('lottery14.json',archive.lottery_files(DAY,folder))

    def test_cloud_lottery_only_does_not_recompute_regular_report(self):
        def write(day):
            output=cloud.p.RESULTS/'14场胜负彩'/f'{day}.json';output.parent.mkdir(parents=True)
            output.write_text(json.dumps(manifest()),encoding='utf-8')
        with patch('cloud.archive.today',return_value=DAY),patch('cloud.p.now',return_value=datetime(2026,12,29,12,17)), \
             patch('cloud.noon.lottery14.run',side_effect=write),patch('cloud.noon.collect') as collect:
            files=cloud.generate(DAY,False,True)
        collect.assert_not_called();self.assertEqual(set(files),{'lottery14.json'})

    def test_local_priority_gate_retries_only_lottery_when_needed(self):
        class FixedDateTime(datetime):
            @classmethod
            def now(cls,tz=None):return datetime(2026,12,29,12,17,tzinfo=tz)
        existing={'status.json':'abc','README.md':'def','matches.csv':'1','matches.html':'2'}
        with TemporaryDirectory() as tmp:
            output=Path(tmp)/'output';summary=Path(tmp)/'summary'
            env={'GITHUB_EVENT_NAME':'schedule','TRIAL':'false','GITHUB_OUTPUT':str(output),'GITHUB_STEP_SUMMARY':str(summary)}
            with patch.dict(os.environ,env),patch('archive.datetime',FixedDateTime),patch('archive.state',return_value=(None,None,existing)):
                archive.check()
            self.assertEqual(output.read_text(),f'run=true\nday={DAY}\nlottery_only=true\n')
            output.write_text('')
            with patch.dict(os.environ,env),patch('archive.datetime',FixedDateTime),patch('archive.state',return_value=(None,None,existing)),patch('archive.lottery_state',return_value='complete'):
                archive.check()
            self.assertEqual(output.read_text(),f'run=false\nday={DAY}\nlottery_only=false\n')




class DualPlans(unittest.TestCase):
    def build(self, valid=14):
        from lottery_plans import make_plans
        data=manifest()
        data.update(schema=2)
        issue=data['issues'][0]
        del issue['cost'],issue['lines']
        entries=[]
        for m in issue['matches']:
            del m['choices']
            if m['number']<=valid:
                entries.append(dict(fixture=m,model={'tierInput':[0,.5,.25,.25]}))
            else:
                for k in ('sid','kickoff','forecast_at','probabilities','first'):del m[k]
        if valid<14:issue['state']=data['state']='incomplete'
        issue['plans']=make_plans(entries)
        return archive.validate_lottery(DAY,data)

    def test_dual_and_partial(self):
        for n,expected in [(8,set()),(9,{'nine'}),(13,{'nine'}),(14,{'nine','sfc'})]:
            data=self.build(n)
            plans=data['issues'][0]['plans']
            self.assertEqual(set(plans),expected)
            for k,v in plans.items():
                self.assertEqual(v['cost'],150)
                self.assertEqual(len(set(v['tickets'])),75)
                self.assertEqual(v['tickets'][0],'3'*len(v['numbers']))
        for update in (dict(cost=152),dict(numbers=[1]*9),dict(tickets=['3'*9]*75)):
            data=self.build()
            data['issues'][0]['plans']['nine'].update(update)
            with self.assertRaises(ValueError):archive.validate_lottery(DAY,data)

    def test_five_slips_for_each_game_and_settlement(self):
        from itertools import product
        from settle_lottery import score
        for valid in (8,11,14):
            data=self.build(valid)
            issue=data['issues'][0]
            entries=[dict(fixture=m,model={'tierInput':[0,.5,.25,.25]}) for m in issue['matches'] if 'sid' in m]
            old=issue['plans']
            issue['plans'],issue['merged']=archive.plans.five_plans(entries)
            self.assertEqual(set(old),set(issue['plans']))
            archive.validate_lottery(DAY,data)
            for key,plan in issue['plans'].items():
                self.assertEqual(plan['numbers'],old[key]['numbers'])
                rows=issue['merged'][key]
                self.assertEqual(len(rows),5)
                self.assertTrue(all(r['count']>1 for r in rows))
                lines=[''.join(x) for r in rows for x in product(*r['row'])]
                self.assertEqual(len(set(lines)),75)
                self.assertCountEqual(lines,plan['tickets'])
                self.assertEqual(plan['cost'],150)
                draw=list('3'*14)
                for slot,code in zip(plan['numbers'],lines[-1]):draw[slot-1]=code
                self.assertEqual(score(plan,''.join(draw))['first'],1)
            if old:
                text=archive.lottery_section(data)
                self.assertEqual(text.count('五张复式'),len(old))
                self.assertNotIn('最少',text)
                self.assertIn('留空场号',text)
                broken=deepcopy(data)
                del broken['issues'][0]['merged']
                with self.assertRaises(ValueError):archive.validate_lottery(DAY,broken)
                issue['merged']['nine'].pop()
                with self.assertRaises(ValueError):archive.validate_lottery(DAY,data)

    def test_minimum_and_lossless_merge(self):
        from itertools import product
        # Four variable fields allow at most 54 entries in a proper box.
        # No two such box sizes sum to 75. A 54+18+3 partition exists.
        plan=dict(numbers=list(range(1,10)),lines=75,cost=150,
                  tickets=[''.join(x)+'33333' for x in product('310','310','310','310')][:75])
        rows=archive.plans.merge_tickets(plan)
        self.assertEqual(len(rows),3)
        self.assertCountEqual([''.join(x) for item in rows for x in product(*item['row'])],plan['tickets'])

    def test_merged_archive_and_reject_mismatch(self):
        for valid in (9,14):
            data=self.build(valid)
            issue=data['issues'][0]
            issue['merged']={k:archive.plans.merge_tickets(v) for k,v in issue['plans'].items()}
            text=archive.lottery_section(archive.validate_lottery(DAY,data))
            self.assertEqual(text.count('最少'),len(issue['plans']))
            self.assertIn('留空场号',text)
            self.assertEqual(sum('注 ' in line and line.endswith('元') for line in text.splitlines()),
                             sum(map(len,issue['merged'].values())))
            bad=deepcopy(data)
            rows=bad['issues'][0]['merged']['nine']
            rows[0]['count']+=1
            with self.assertRaises(ValueError):archive.validate_lottery(DAY,bad)
            rows[0]['count']-=1
            cells=rows[0]['row']
            cells[:]=[c.translate(str.maketrans('310','103')) if len(c)==1 else c for c in cells]
            with self.assertRaises(ValueError):archive.validate_lottery(DAY,bad)

    def test_scoring_uses_draw_order_and_counts_all_awards(self):
        from settle_lottery import score
        plan={'numbers':list(range(1,15)), 'tickets':['3'*14,'3'*13+'1','0'+'3'*13,'1'*14]}
        self.assertEqual(score(plan,'3'*14),dict(best=14,first=1,second=2))
        self.assertEqual(score({'numbers':[1,2,3,4,5,6,7,8,14],'tickets':['3'*8+'0']},'3'*13+'0')['first'],1)

    def test_conflicting_draw_stays_pending(self):
        import settle_lottery as tracker
        with patch.object(tracker,'detail',return_value='0'*14):
            with self.assertRaises(ValueError):
                tracker.settle({'number':'26190'},{'26190':'3'*14})

    def test_pending_is_not_a_miss(self):
        from lottery_plans import tracking_summary
        msg=tracking_summary({'26190':dict(games=['sfc','nine'])})
        self.assertTrue(all('已核 0 期，待核 1 期' in line for line in msg))

if __name__=='__main__':unittest.main()
