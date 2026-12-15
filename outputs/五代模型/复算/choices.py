"""主方案与预设对照。缺少可验证的同公司午前报价时保留原3.1。"""
from contrast import *
from collections import OrderedDict
NAMES=OrderedDict(base='3.1 时点重建',primary='五代主方案',high='五代高门槛',dual='五代多信号首平',
                   strength='五代加强战绩',plain='五代不作回退',top='五代概率最高项',opening='五代仅初盘',
                   odds='仅跟最低初赔',form='仅过往战绩与历史盘')
def supported(d,p):
    # 仅在多个独立来源都支持低比分或两队接近时扩大选平范围。
    h=d['has']
    slow=(h&(d['total']<=2.30))|(~h&(d['pace']<=2.45))
    relative=recouple(d['skill'])
    balanced=(relative.max(1)-relative[:,1]<.155)&(relative[:,1]>=.263)
    current=recouple(d['now'])
    recent=(current[:,1]>=.29)&(current.max(1)-current[:,1]<=.09)
    plus=(slow.astype(int)+balanced.astype(int)+recent.astype(int))>=2
    return np.where(plus,decide(p,.29,.105),decide(p,.305,.115))
def strategies(d,p,p0=None):
    assert (d['base']>=0).all()
    q=d['baseprob'];base=d['base']
    have=d['observed']>0
    res={'base':(q,base)}
    def with_base(x,f):
        return (np.where(have[:,None],x,q),np.where(have,f,base))
    res['primary']=with_base(p,decide(p,.305,.115))
    res['high']=with_base(p,decide(p,.305,.075))
    res['dual']=with_base(p,supported(d,p))
    enhanced=distinct(d,p,.36)
    res['strength']=(enhanced,decide(enhanced,.305,.115))
    res['plain']=(p,decide(p,.305,.115))
    res['top']=(p,p.argmax(1))
    if p0 is not None:res['opening']=(p0,decide(p0,.305,.115))
    res['odds']=(recouple(d['common']),d['prices'].argmin(1))
    res['form']=(recouple(d['skill']),recouple(d['skill']).argmax(1))
    return res
def report(d,y):
    a,target,pr,periods=roll(d,y)
    res={}
    for key,(prob,f) in strategies(a,pr).items():
        s=metrics(target,a['fav'],f,prob)
        ds=[int(np.sum(f[m]==target[m])-np.sum(a['base'][m]==target[m])) for m in periods]
        res[key]=s|dict(periods=ds)
    return res
if __name__=='__main__':
    d=load('开发')
    for key,s in report(d,d.pop('target')).items():print(key,*[s[k] for k in ['hit','picked','drawhit']],round(s['prec']*100,2),round(s['agree']*100,2),s['periods'])
