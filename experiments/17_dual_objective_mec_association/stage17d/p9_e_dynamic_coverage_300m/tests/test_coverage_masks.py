import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
REPO=ROOT.parents[3]
for p in [REPO/'experiments/17_dual_objective_mec_association/stage17c',REPO/'experiments/17_dual_objective_mec_association/src',REPO/'experiments/16_cumulative_e2e_association/p1',REPO/'experiments/12_hetero_mec_association/scripts']:
 sys.path.insert(0,str(p))
from config17 import Stage17Config
from env17 import EpisodeEnv17
from multimodal17 import calculate_uplink_payload_bits
cfg=Stage17Config(coverage_m=300.0,enforce_coverage=True,enforce_deadline=False,enforce_energy=False)
pos=np.array([0.0,0.0],np.float32)
types=['small','medium','ts','tm','large']*2
nodes=[]
for i,d in enumerate([0,100,200,299,300,301,400,500,600,700]):
 nodes.append({'x':float(d),'y':0.0,'model_type':types[i],'gbs_id':f'G{i}'})
env=object.__new__(EpisodeEnv17); env.nodes=nodes; env.pos=pos; env.enc_ms=10.0; env.cfg=cfg
env.flops_map={'small':5.0,'medium':50.0,'ts':100.0,'tm':200.0,'large':400.0}
env.payload=calculate_uplink_payload_bits(cfg); env.remaining_energy_j=1e9
rows=env.candidate_table()
assert [r['coverage_valid'] for r in rows]==[True]*5+[False]*5, [r['coverage_valid'] for r in rows]
assert rows[3]['coverage_valid'] and rows[4]['coverage_valid'] and not rows[5]['coverage_valid']
# all nodes out of coverage -> no feasible, never fall back to an invalid node
for n in nodes: n['x']=301.0
rows=env.candidate_table(); assert not any(r['feasible'] for r in rows)
# one feasible
for i,n in enumerate(nodes): n['x']=301.0
nodes[4]['x']=300.0; rows=env.candidate_table(); assert sum(r['feasible'] for r in rows)==1
print('coverage mask tests PASS')
