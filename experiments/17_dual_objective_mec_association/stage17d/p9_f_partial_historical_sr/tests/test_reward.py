import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rewards'))
from reward_p9f import P9FReward
r=P9FReward(hist=[1]*40+[0]*60); r.begin_episode(); assert abs(r.sr_base-.4)<1e-9
out=r.step(0,True,True); assert abs(out[2]-(1-.5*.4))<1e-12
r=P9FReward(hist=[1]*40+[0]*60); r.begin_episode(); out=r.step(0,True,False); assert abs(out[2]-(-.5*.4))<1e-12
# telescope
r=P9FReward(hist=[1]*55+[0]*45); r.begin_episode(); d=0; tot=0
for i in range(30): d+=200; tot+=r.step(d,False,False)[0]
tot+=r.step(d,True,True)[0]
assert abs(tot-(10000/7000-10+1-.5*.55))<1e-9
print('P9-F reward tests PASS')
