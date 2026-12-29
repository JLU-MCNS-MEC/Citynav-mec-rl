# TRAIN1500 Construction Report

- Time: 2026-12-29 09:06:20
- Source validated pool: `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9/configs/train_tasks.json` (4000 unique tasks, SHA `91e27f80efcee7bd87190da7cdc1c416a7755023109f35098f88b2fa10f3316a`); Train1000 reference from `/home/zhangty/workspaces/Citynav-mec-rl/experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json` (SHA `651d9eabb519a306106890a605a7163457367a7d306d4fbff5a566c3f0ccd4af`, 1000 tasks).
- Nested design: **Train1500 = Train1000 ∪ Extra500**; Train1000∩Extra500 = ∅ (key/coord intersection 0); Extra500 drawn from remaining validated pool by same map × start-target distance-quartile proportional stratified sampling as Train1000 with fixed seed 20261229; no algorithm reward/SR/closed-loop used.
- Exclusions applied before sampling: Train1000, Dev-300, Val-Seen, Val-Unseen, Test-Unseen, known local dev/eval sets (`k4_dev_300`, `p9_dev300_build`, `p9j_dev_val`, `p9j_dev_test`). Pool overlap counts: train1000: key=1000/coord=1000, dev300: key=50/coord=50, val_seen: key=39/coord=0, val_unseen: key=0/coord=0, test_unseen: key=0/coord=0, k4_dev_300: key=53/coord=53, p9_dev300_build: key=0/coord=0, p9j_dev_val: key=100/coord=100, p9j_dev_test: key=100/coord=100.
- Available pool after exclusions: 2865; sampled Extra500: 500; validation errors: 0; Extra500 vs Dev-300 key/coord overlap=0/0; vs Val-Seen=0/0; vs Val-Unseen=0/0; vs Test-Unseen=0/0.
- Round orders: 4 independent permutations of 0..1499 (seed 20261246); each round complete/unique; all 6000 episodes each task exactly 4 times; boundary episodes Ep1499→round1,pos1498,order_idx249,task cambridge_block_13:12686, Ep1500→round1,pos1499,order_idx554,task cambridge_block_19:15323, Ep1501→round2,pos0,order_idx1179,task birmingham_block_1:880, Ep2999→round2,pos1498,order_idx1231,task birmingham_block_9:5949, Ep3000→round2,pos1499,order_idx885,task cambridge_block_28:20917, Ep3001→round3,pos0,order_idx1487,task cambridge_block_18:14993, Ep4499→round3,pos1498,order_idx503,task birmingham_block_7:5498, Ep4500→round3,pos1499,order_idx797,task cambridge_block_23:19455, Ep4501→round4,pos0,order_idx337,task cambridge_block_33:21818, Ep5999→round4,pos1498,order_idx1350,task cambridge_block_9:10736, Ep6000→round4,pos1499,order_idx1044,task cambridge_block_21:18638.
- SHA256: train1500_tasks `a74b18b217a46475a488128d95f5398a9b6f0a099fa3c19514c33f0111995bbc`; round_orders_1500 `ab45bc1c323aaa8d2ef20e53ac34ad9888b9dd987ec852f5f2d50a103a1cc555`; episode_mapping `6f2d01e96b5a7ecccb528304e4155fda64dadb208327c17d91b9c64fc42bf020`.

## Distribution summary

- **train1000** (n=1000): distance mean=191.289 m, std=99.815, min=10.701, p25=115.343, median=184.281, p75=262.372, max=520.477; maps=24.
- **extra500** (n=500): distance mean=192.714 m, std=101.058, min=8.730, p25=113.392, median=187.218, p75=263.697, max=488.229; maps=22.
- **train1500** (n=1500): distance mean=191.764 m, std=100.200, min=8.730, p25=114.099, median=184.812, p75=263.101, max=520.477; maps=24.

Note: P9/P8 train4000 pool schema stores map, episode index, start pose and target; teacher trajectory length/instruction-length fields are not present in this pool schema. Extra500 inherits the original P9/P8 teacher-trajectory quality/validity-filtered pool and was sampled without reward/SR feedback; no new predictor or MEC expert training is performed.

Files: `configs/train1000_reference.json`, `configs/extra500_tasks.json`, `configs/train1500_tasks.json`, `configs/round_orders_1500.json`, `configs/episode_task_mapping_6000.csv`, `configs/train1500_manifest.json`, `configs/task_overlap_audit.json`, `reports/task_distribution_comparison.csv`, `reports/task_distribution_map_comparison.csv`, `plots/task_distribution_comparison.png/pdf`.

