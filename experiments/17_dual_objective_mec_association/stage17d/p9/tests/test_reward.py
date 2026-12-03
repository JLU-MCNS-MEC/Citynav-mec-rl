import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rewards'))
from reward_p9 import RewardP9
class E: success=False
def run(seq, success):
    e=E(); e.success=success; r=RewardP9(); r.reset(e); total=0.0
    for d,done in seq: total+=r.step(e,{'d_coll_ms':d},done)
    return total,r.total
# nonterminal steps, failure terminal
t,s=run([(1000,False),(2000,False),(3000,True)],False)
assert abs(t-(-0.3*6000/10000))<1e-12 and abs(s-t)<1e-12
# success terminal adds 1 exactly once
t,s=run([(1000,False),(2000,True)],True)
assert abs(t-(1-0.3*3000/10000))<1e-12 and abs(s-t)<1e-12
# one-step success and no-service terminal
t,s=run([(0,True)],True); assert abs(t-1)<1e-12
t,s=run([(0,True)],False); assert abs(t)<1e-12
print('reward_p9 PASS')
