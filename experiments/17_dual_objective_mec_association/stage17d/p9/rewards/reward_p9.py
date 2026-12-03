"""P9 configurable scalarization; default reproduces P8 exactly."""
class RewardP9:
    def __init__(self, delay_weight=0.3, success_weight=1.0):
        self.w=float(delay_weight)
        self.q=float(success_weight)
        self.reset()
    def reset(self, env=None):
        self.total=0.0
    def step(self,env,info,done):
        d=float(info.get("d_coll_ms",0.0) or 0.0)
        r=-self.w*d/10000.0 + self.q*float(done and env.success)
        self.total+=r
        return r
