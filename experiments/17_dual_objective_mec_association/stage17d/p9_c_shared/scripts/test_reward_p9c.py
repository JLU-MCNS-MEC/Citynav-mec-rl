import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'rewards'))
from reward_p9c import RewardP9C
lam=.3; d0=1000
for D in [6000,8000,10000,12000,15000]:
    c1=RewardP9C('c1',lam,d0); c2=RewardP9C('c2',lam)
    print(D, round(c1.terminal(True,D),4), round(c2.terminal(True,D),4),
          round(c1.terminal(False,D),4), round(c2.terminal(False,D),4))
assert abs(RewardP9C('c1').terminal(True,6000)-(1+lam*10000/7000))<1e-12
assert RewardP9C('c1').terminal(False,6000)==0.0
assert abs(RewardP9C('c2').terminal(False,8000)-lam*10000/8000)<1e-12
print('P9-C reward tests PASS')
