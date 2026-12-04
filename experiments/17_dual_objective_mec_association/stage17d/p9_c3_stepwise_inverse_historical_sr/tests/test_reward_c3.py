import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rewards'))
from reward_c3 import C3Reward
r=C3Reward(hist=[1]*55+[0]*45); r.begin_episode(); assert abs(r.sr_base-.55)<1e-12
vals=[]
for i in range(1,6): vals.append(r.step(200*i,False,False)[1])
expect=[-1.6666667,-1.1904762,-0.8928571,-0.6944444,-0.5555556]
assert all(abs(a-b)<1e-5 for a,b in zip(vals,expect)),vals
# telescope and terminal success
r=C3Reward(hist=[1]*55+[0]*45); r.begin_episode(); tot=0; d=0
for i in range(30): d+=200; tot+=r.step(d,False,False)[0]
tot+=r.step(d,True,True)[0]
G=10000/(6000+1000)-10+(1-.55)
assert abs(tot-G)<1e-9,(tot,G)
# failure terminal
r=C3Reward(hist=[1]*55+[0]*45); r.begin_episode(); tot=0; d=0
for i in range(30): d+=200; tot+=r.step(d,False,False)[0]
tot+=r.step(d,True,False)[0]
assert abs(tot-(10000/7000-10-.55))<1e-9
# no-service terminal
r=C3Reward(hist=[1]*55+[0]*45); r.begin_episode(); r.step(0,False,False); out=r.step(0,True,False)
assert abs(out[1])<1e-12 and abs(out[0]+.55)<1e-12
# history update/window
r=C3Reward(hist=[1]*100); r.begin_episode(); r.end_episode(0)
assert len(r.hist)==100 and r.sr_base==1.0
print('C3 reward tests PASS')
