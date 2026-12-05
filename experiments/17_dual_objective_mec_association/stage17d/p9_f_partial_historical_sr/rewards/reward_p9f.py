"""P9-F: C3 stepwise inverse delay with partial historical-SR centering."""
from __future__ import annotations
from collections import deque

class P9FReward:
    def __init__(self, beta=0.5, delay_weight=1.0, success_weight=1.0,
                 d0=1000.0, window=100, hist=None):
        self.beta=float(beta); self.lam_d=float(delay_weight)
        self.lam_s=float(success_weight); self.d0=float(d0); self.window=int(window)
        self.hist=deque(list(hist or [])[-self.window:], maxlen=self.window)
        self.sr_base=0.5; self.d_prev=0.0
    def begin_episode(self):
        self.sr_base=float(sum(self.hist)/len(self.hist)) if self.hist else 0.5
        self.d_prev=0.0
        return self.sr_base
    def step(self,d_new,done,success):
        d=float(d_new)
        r_lat=self.lam_d*(10000.0/(d+self.d0)-10000.0/(self.d_prev+self.d0))
        self.d_prev=d
        r_sr=self.lam_s*((1.0 if success else 0.0)-self.beta*self.sr_base) if done else 0.0
        return r_lat+r_sr, r_lat, r_sr
    def end_episode(self,success):
        self.hist.append(1 if success else 0)
