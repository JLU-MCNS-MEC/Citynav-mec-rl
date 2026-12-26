# K11-A-NetDepth-FixedLR Network Architecture & Complexity Audit

- Time: 2026-12-26 09:47:25
- Architecture: 159 -> Linear(159,256) -> ReLU -> Linear(256,256) -> ReLU -> Linear(256,256) -> ReLU -> output (10 for Q/actor logits; historical ActorCritic auxiliary v head also retained with Linear(256,1)).
- No Attention/LayerNorm/BatchNorm/Dropout/Residual/Dueling/new predictor/new state feature/new branch.
- Q network theoretical parameter count: Linear(159,256)=40960 + Linear(256,256)=65792 + Linear(256,256)=65792 + Linear(256,10)=2570 = **175114** (PyTorch verified below).
- ActorCritic full network = body(3 hidden Linear+ReLU) + pi head(256->10) + historical auxiliary v head(256->1) = 175371 params; deployment action path (body+pi) = 175114 params; auxiliary v head = 257 params.
- Theoretical MACs per sample (multiply-accumulate) Q/action path: 159*256 + 256*256 + 256*256 + 256*10 = 174336; FLOPs ≈ 2*MACs = 348672. ActorCritic full forward adds 256*1=256 MACs for v head -> 174592 MACs / 349184 FLOPs.
- Original 2-layer 256-256 Q/action path params 109322, MACs 108800; 3-layer increase: params +60.18%, MACs +60.24%.

## Per-algorithm PyTorch verification

| Task | Algo | Online trainable params | Target params | All module params | Deployment decision params | Deployment MACs/sample | Deployment FLOPs/sample | Target/online match | All opt LR=1e-4 |
|---|---|---|---|---|---|---|---|---|---|
| D1 | DDQN | 175114 | 175114 | 350228 | 175114 | 174336 | 348672 | True | True |
| D2 | DDPG | 350485 | 350485 | 700970 | 175114 | 174336 | 348672 | True | True |
| D3 | TD3 | 525599 | 525599 | 1051198 | 175114 | 174336 | 348672 | True | True |
| D4 | SAC | 525599 | 350228 | 875827 | 175114 | 174336 | 348672 | True | True |

## Per-module breakdown

### DDQN
- q (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- qt (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- Optimizer LRs: {'opt': [0.0001]}
### DDPG
- q (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- qt (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- pi (ActorCriticNetDepth): hidden_dims=[256, 256, 256], params=175371, Linear=5, ReLU=3, MACs=174592, FLOPs=349184; layers=[(159, 256), (256, 256), (256, 256), (256, 10), (256, 1)]
- pit (ActorCriticNetDepth): hidden_dims=[256, 256, 256], params=175371, Linear=5, ReLU=3, MACs=174592, FLOPs=349184; layers=[(159, 256), (256, 256), (256, 256), (256, 10), (256, 1)]
- Optimizer LRs: {'opt_q': [0.0001], 'opt_pi': [0.0001]}
### TD3
- q1 (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q2 (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q1t (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q2t (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- pi (ActorCriticNetDepth): hidden_dims=[256, 256, 256], params=175371, Linear=5, ReLU=3, MACs=174592, FLOPs=349184; layers=[(159, 256), (256, 256), (256, 256), (256, 10), (256, 1)]
- pit (ActorCriticNetDepth): hidden_dims=[256, 256, 256], params=175371, Linear=5, ReLU=3, MACs=174592, FLOPs=349184; layers=[(159, 256), (256, 256), (256, 256), (256, 10), (256, 1)]
- Optimizer LRs: {'opt_q': [0.0001], 'opt_pi': [0.0001]}
### SAC
- q1 (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q2 (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q1t (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- q2t (QNetNetDepth): hidden_dims=[256, 256, 256], params=175114, Linear=4, ReLU=3, MACs=174336, FLOPs=348672; layers=[(159, 256), (256, 256), (256, 256), (256, 10)]
- ac (ActorCriticNetDepth): hidden_dims=[256, 256, 256], params=175371, Linear=5, ReLU=3, MACs=174592, FLOPs=349184; layers=[(159, 256), (256, 256), (256, 256), (256, 10), (256, 1)]
- Optimizer LRs: {'opt_q': [0.0001], 'opt_pi': [0.0001], 'opt_alpha': [0.0001]}
