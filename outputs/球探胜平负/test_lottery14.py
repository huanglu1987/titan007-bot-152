from datetime import date,datetime
from dataclasses import replace
import unittest

from lxml import html

from lottery14 import (Match,coupon,issue_tables,notice_range,same_match,BUDGET,LABELS,issue_record)


class TestLottery14(unittest.TestCase):
    def table(self,count=14):
        rows=['<tr><td>期号</td><td>赛制</td><td>序号</td><td>主队</td><td>客队</td><td>比赛日期</td></tr>']
        for number in range(1,count+1):
            prefix='<td>第26190期</td><td>英超</td>' if number==1 else '<td>英冠</td>' if number==8 else ''
            rows.append(f'<tr>{prefix}<td>{number}</td><td>主{number}</td><td>客{number}</td><td>2026-12-30</td></tr>')
        rows.append('<tr><td>开售时间：2026-12-27 20:00 停售时间：2026-12-29 22:00 开奖日期：2026-12-31</td></tr>')
        return '<table>'+''.join(rows)+'</table>'

    def test_only_complete_14_matches_and_deadline(self):
        data=issue_tables(html.fromstring('<div>'+self.table()+self.table(12)+'</div>'),'official')
        self.assertEqual(len(data),1);issue=data[0]
        self.assertEqual(issue.number,'26190');self.assertEqual(issue.closing,'2026-12-29 22:00')
        self.assertEqual([m.number for m in issue.matches],list(range(1,15)))
        self.assertEqual(issue.matches[7].league,'英冠');self.assertIsInstance(issue_record(issue)['matches'],list)

    def test_announcement_week_across_year(self):
        self.assertEqual(notice_range('关于下发足球彩票1月1日-1月7日奖期竞猜场次安排的通知',date(2026,12,29)),(date(2027,1,1),date(2027,1,7)))

    def test_exact_fixture_alias_and_date(self):
        match=Match(11,'英冠','沃特福德','伍尔弗汉普顿','2026-12-30')
        row={'league':'英冠','home':'沃特福德','away':'狼队','at':'2026-12-30 03:45'}
        self.assertTrue(same_match(match,row));self.assertFalse(same_match(replace(match,day='2026-12-31'),row))
        self.assertFalse(same_match(replace(match,league='英超'),row));self.assertFalse(same_match(replace(match,home='其他队'),row))

    def test_coupon_budget_and_original_model_first(self):
        selection,count,cost=coupon([[1/3]*3]*14,['平局']*14)
        self.assertEqual(count,72);self.assertEqual(cost,144)
        self.assertTrue(all(1 in x for x in selection));self.assertLessEqual(cost,BUDGET)
        product=1
        for options in selection:product*=len(options)
        self.assertEqual(product,count)
        with self.assertRaises(ValueError):coupon([[1/3]*3]*13,['主胜']*13)
        # A less-probable formal first must still be included in every coupon.
        choices,_,_=coupon([[.7,.2,.1]]*14,['客胜']*14)
        self.assertTrue(all(2 in x for x in choices))


if __name__=='__main__':unittest.main()
