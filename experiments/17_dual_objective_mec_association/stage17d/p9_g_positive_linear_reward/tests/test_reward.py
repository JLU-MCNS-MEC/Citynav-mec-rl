import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rewards'))
from reward_p9g import P9GReward
# fixed single-step differences at Dref=35000
r=P9GReward(); r.begin_episode(); ds=[]
for i in range(1,9):
 d=50*i; rl=r.step(d,False,False)[1]; ds.append(round(rl,6))
print(ds)
# telescope success/failure
for succ,D in [(True,0),(True,3000),(True,10000),(True,20000),(True,35000),(False,0),(False,3000),(False,20000)]:
 r=P9GReward(); r.begin_episode(); tot=0.0; d=0
 # one terminal service at D
 tot+=r.step(D,True,succ)[0]
 G=(1 if succ else 0)+2*max(0,1-D/35000)
 assert abs(tot-G)<1e-9,(tot,G)
# multi-step no service terminal: delay delta 0 but terminal bonus
r=P9GReward(); r.begin_episode(); out=r.step(0,True,False); assert abs(out[0]-2.0)<1e-12
print('P9-G reward tests PASS')
