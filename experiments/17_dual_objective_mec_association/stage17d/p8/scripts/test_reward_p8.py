import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rewards"))
from reward_p8 import RewardP8

class E: success=False
r=RewardP8()
r.reset(None)
assert abs(r.step(E(), {"d_coll_ms": 5000}, False) + 0.1) < 1e-12
r.step(E(), {"d_coll_ms": 5000}, True)  # failure terminal: no +1
e=E(); e.success=True
assert abs(r.step(e, {"d_coll_ms": 2000}, True) - (-0.04 + 1.0)) < 1e-12
# one-step success
r.reset(None); e=E(); e.success=True
assert abs(r.step(e, {"d_coll_ms": 1000}, True) - 0.98) < 1e-12
# no-service terminal
r.reset(None); e=E(); e.success=False
assert r.step(e, {}, True) == 0.0
print("P8 reward tests PASS")
