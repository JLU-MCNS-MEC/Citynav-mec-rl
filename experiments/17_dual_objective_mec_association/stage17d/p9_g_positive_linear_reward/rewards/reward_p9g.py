"""P9-G positive linear delay reward with fixed terminal budget."""
from __future__ import annotations
from collections import deque

class P9GReward:
    def __init__(self, delay_weight=2.0, success_weight=1.0,
                 delay_ref_ms=35000.0, window=100, hist=None):
        self.lam=float(delay_weight); self.lam_s=float(success_weight)
        self.ref=float(delay_ref_ms); self.d_prev=0.0
        self.window=int(window); self.hist=deque(list(hist or [])[-self.window:], maxlen=self.window)
        self.sr_base=0.5
    def begin_episode(self):
        self.sr_base=float(sum(self.hist)/len(self.hist)) if self.hist else 0.5
        self.d_prev=0.0
    def F(self,d):
        return self.lam*max(0.0,1.0-float(d)/self.ref)
    def step(self,d_new,done,success):
        d=float(d_new)
        r_d=self.F(d)-self.F(self.d_prev)
        terminal=(self.lam+self.lam_s*(1.0 if success else 0.0)) if done else 0.0
        self.d_prev=d
        return r_d+terminal, r_d, self.lam_s*(1.0 if success else 0.0), terminal
    def end_episode(self,success):
        self.hist.append(1 if success else 0)
