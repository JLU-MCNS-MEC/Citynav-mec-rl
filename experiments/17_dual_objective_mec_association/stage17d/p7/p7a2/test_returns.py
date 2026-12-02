import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from returns import nstep_transitions, gae, finite_replay_row

# terminal at t=1; no window may cross it
r=[1.0, 0.5, 9.0, 9.0]; term=[0,1,1,1]
out=nstep_transitions(r,term,5)
assert out[0] == (1.5,1,1.0), out[0]
assert out[1] == (0.5,1,1.0)
# step-cap is terminal at the last step, not a bootstrap
r=[0.0,0.0,0.0]; term=[0,0,1]
out=nstep_transitions(r,term,5)
assert out[0][2] == 1.0 and out[0][1] == 2
# GAE does not connect the terminal to a next task
adv=gae([1.0,0.0,0.0],[0.5,0.4,0.3],[0,0,1],1.0,0.95)
assert len(adv)==3 and np.isfinite(adv).all()
# replay guards
assert finite_replay_row(np.zeros(3),np.ones(2),0,0.1,np.zeros(3),np.ones(2),0.0)
assert not finite_replay_row(np.array([np.nan,0,0]),np.ones(2),0,0.1,np.zeros(3),np.ones(2),0.0)
print("P7 return tests PASS")
