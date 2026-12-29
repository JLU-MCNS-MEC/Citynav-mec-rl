# Experiment State — K11-A Task-Scale 1500x4 + C1 6000 (FINAL)

- Final status time: 2026-12-29 19:32:12
- Status: **pre_push_acceptance_ready_pending_github_verify**; pre-push all pass=True; GitHub remote verified=False; final all pass=False.
- Route A: six DRL six-candidate C1 [3500..6000] complete (36 Dev-300); formal nine-strategy Val-Seen 2498 complete/reused+audited; fixed Min-Latency/Max-Quality-SR/RAGA-SR reused.
- Route B: Train1500 nested (Train1000+Extra500, overlap audit pass) × 4 rounds; six algorithms fresh Ep0 seed42 complete 6000 episodes each (36,000 episodes); checkpoints Ep500..6000 + last.pt retained on server; no route-B closed-loop.
- Final report: K11A_TASK_SCALE_1500_AND_C1_6000_FINAL_REPORT.md; acceptance/audit/checkpoint SHA manifest/completion manifest in final_status/.
- Own services cleanup only after Stage5/Stage5b remote verification; other experiments/users untouched.

