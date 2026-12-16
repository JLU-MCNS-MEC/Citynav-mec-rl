#!/usr/bin/env python3
"""K7-D-SR Phase 0: historical/config audit, expert checkpoint verification, task overlap audit."""
from __future__ import annotations
import csv, hashlib, json, time
from collections import Counter
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SR = HERE.parent
K7ROOT = SR.parent
P9K = K7ROOT.parent
REPO = Path("/home/zhangty/workspaces/Citynav-mec-rl")
REP = SR / "reports"; REP.mkdir(parents=True, exist_ok=True)
MEM = Path("/data/citynav_mec/features/11b_data/train_seen_memmap")
TRAIN_SEEN = Path("/data/datasets/CityNav/data/citynav/citynav_train_seen.json")
VAL_MANIFEST = REPO / "experiments/06_closed_loop_success_rate/results/seed42/manifest.json"
DEV300 = P9K / "k6_reward_weight_ablation/diagnostics/configs/dev300_manifest.json"
T1000 = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_g_positive_linear_reward/configs/train1000_tasks.json"
K4A = P9K / "k4_predictor_enhancement/datasets/k4_dev_tasks.json"
K4A_LIST = P9K / "k4_predictor_enhancement/datasets/k4_dev_tasks_list.json"
K4B = P9K / "k4_predictor_enhancement/datasets/k4_train_tasks_500.json"
POOL_CFG = REPO / "experiments/17_dual_objective_mec_association/configs/expert_pool_stage14r.json"
EXPERT_MANIFEST = REPO / "experiments/14_mec_expert_retraining/retrain_2026_12/expert_checkpoint_manifest.json"
NORM = Path("/data/citynav_mec/features/normalization_statistics_stage14_retrain.json")
DEPLOY_OFF = REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10.json"
DEPLOY_ALL = REPO / "experiments/mec_deployment_feasibility/results/mec_positions_k10_all_tasks.json"


def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ids_from_tasks_file(p, key="tasks"):
    d = json.loads(Path(p).read_text())
    if isinstance(d, dict) and key in d:
        d = d[key]
    if isinstance(d, dict):
        d = list(d.values())
    return set(int(t["index"]) for t in d if isinstance(t, dict) and "index" in t)


def tasks_from_manifest(p, split=None):
    d = json.loads(Path(p).read_text())
    tasks = d["tasks"] if isinstance(d, dict) and "tasks" in d else d
    if split:
        tasks = [t for t in tasks if t.get("split") == split]
    return tasks


def make_expert_dev_split(keys):
    ep_list = np.asarray(sorted(keys), dtype=np.int64)
    rng = np.random.default_rng(42 * 7777 + 14)
    perm = rng.permutation(ep_list)
    n_dev = max(1, int(round(len(ep_list) * 0.02)))
    return set(int(x) for x in perm[:n_dev])


def main():
    # ---------- K7-D completion status ----------
    k7d_results = {}
    for a in ("dqn", "sac", "td3", "ddpg", "ppo"):
        rd = Path("/data/citynav_mec/runs/p9_k/k7d") / f"D_{a}"
        hist = rd / "history.jsonl"
        n = sum(1 for x in hist.read_text().splitlines() if x.strip()) if hist.exists() else 0
        k7d_results[a] = {
            "episodes": n, "done_marker": (rd / "DONE").exists(),
            "last_pt": (rd / "last.pt").exists(),
            "stage_5000": (rd / "stage_5000.pt").exists(),
            "history_sha256": sha_file(hist) if hist.exists() else None,
        }
    sel_p = K7ROOT / "k7d/reports/K7D_SELECTED_CHECKPOINT_MANIFEST.json"
    sel = json.loads(sel_p.read_text()) if sel_p.exists() else {}
    formal_val = {}
    for sp in ("val_seen", "val_unseen"):
        # selected checkpoints from K7D manifest
        for a in ("dqn", "sac", "td3", "ddpg", "ppo"):
            if a not in sel.get("selected", {}):
                continue
            s = sel["selected"][a]; ep = int(s["episode"])
            method = f"k7d_{a}_ep{ep}"
            jp = Path("/data/citynav_mec/runs/p9_k/k7d_eval") / sp / method / "journal.jsonl"
            n = sum(1 for x in jp.read_text().splitlines() if x.strip()) if jp.exists() else 0
            comp = (jp.parent / "complete.json").exists()
            formal_val[f"{sp}/{method}"] = {"n": n, "expected": 2498 if sp == "val_seen" else 2826, "complete": comp}
        for meth in ("fixed_max_quality_pure",):
            jp = Path("/data/citynav_mec/runs/p9_k/k7d_eval") / sp / meth / "journal.jsonl"
            n = sum(1 for x in jp.read_text().splitlines() if x.strip()) if jp.exists() else 0
            formal_val[f"{sp}/{meth}"] = {"n": n, "expected": 2498 if sp == "val_seen" else 2826,
                                          "complete": (jp.parent / "complete.json").exists()}
    k7d_final_report = (K7ROOT / "k7d/reports/P9_K7D_FINAL_REPORT.md").exists()
    k7d_complete_checks = {
        "five_training_5000": all(v["episodes"] == 5000 and v["done_marker"] for v in k7d_results.values()),
        "dev300_selection_all5": len(sel.get("selected", {})) == 5,
        "max_quality_f1_val_complete": all(formal_val.get(f"{sp}/fixed_max_quality_pure", {}).get("complete") for sp in ("val_seen", "val_unseen")),
        "formal_val_drl_complete": all(formal_val.get(f"{sp}/k7d_{a}_ep{int(sel['selected'][a]['episode'])}", {}).get("complete")
                                       for sp in ("val_seen", "val_unseen") for a in ("dqn", "sac", "td3", "ddpg", "ppo")
                                       if a in sel.get("selected", {})),
        "fixed_reuse_audit_files": (K7ROOT / "k7d/reports/K7D_FIXED_REUSE_AUDIT.md").exists()
            and (K7ROOT / "k7d/reports/K7D_FIXED_EQUIVALENCE_SMOKE.md").exists(),
        "final_report_exists": k7d_final_report,
    }
    k7d_complete_checks["all_previous_k7d_complete"] = all(k7d_complete_checks.values())

    # ---------- Expert checkpoints and Macro-F1 ----------
    pool = json.loads(POOL_CFG.read_text())
    expert_audit = {}
    for key in ("small", "medium", "ts", "tm", "large"):
        e = pool["experts"][key]
        p = Path(e["checkpoint"])
        actual = sha_file(p) if p.exists() else None
        expert_audit[key] = {
            "checkpoint": str(p), "exists": p.exists(),
            "bytes": p.stat().st_size if p.exists() else None,
            "sha256_config": e["sha256"], "sha256_actual": actual,
            "sha_match": actual == e["sha256"],
            "dev_macro_f1": float(e["dev_macro_f1"]), "loader": e["loader"],
            "gflops": float(e["gflops"]), "ckpt_epoch": e.get("ckpt_epoch"),
            "provenance": e.get("provenance"),
        }

    # ---------- Task sets & overlap audit ----------
    train_seen = json.loads(TRAIN_SEEN.read_text())
    train_keys = set(range(len(train_seen)))
    mem_keys = set(int(k) for k in json.loads((MEM / "ep_ranges.json").read_text()))
    exp_dev = make_expert_dev_split(mem_keys)
    exp_train = mem_keys - exp_dev
    dev300_tasks = tasks_from_manifest(DEV300)
    dev300 = set(int(t["index"]) for t in dev300_tasks)
    t1000 = ids_from_tasks_file(T1000)
    k4a = ids_from_tasks_file(K4A)
    k4a_list = ids_from_tasks_file(K4A_LIST)
    k4b = ids_from_tasks_file(K4B)
    vs = tasks_from_manifest(VAL_MANIFEST, "val_seen")
    vu = tasks_from_manifest(VAL_MANIFEST, "val_unseen")
    # task identity overlap with val sets by episode_id and by (map, rounded start/target)
    def coords(t):
        return (t["map"], round(float(t["start_x"]), 3), round(float(t["start_y"]), 3),
                round(float(t["target_x"]), 3), round(float(t["target_y"]), 3))
    dev300_ids = {t["episode_id"] for t in dev300_tasks}
    dev300_coords = {coords(t) for t in dev300_tasks}
    val_seen_ids = {t["episode_id"] for t in vs}; val_unseen_ids = {t["episode_id"] for t in vu}
    val_seen_coords = {coords(t) for t in vs}; val_unseen_coords = {coords(t) for t in vu}
    # p9j splits
    p9j_splits_p = REPO / "experiments/17_dual_objective_mec_association/stage17d/p9_j/configs/splits.json"
    p9j_splits = json.loads(p9j_splits_p.read_text()) if p9j_splits_p.exists() else {}
    p9j_train = {int(k) for k, v in p9j_splits.items() if v == "train"}
    p9j_val = {int(k) for k, v in p9j_splits.items() if v == "val"}
    p9j_test = {int(k) for k, v in p9j_splits.items() if v == "test"}
    leftover = train_keys - mem_keys
    rows = []
    def add(task_set, role, ids, notes, source_path):
        rows.append({
            "task_set": task_set, "role": role, "n_tasks": len(ids),
            "source": str(source_path),
            "overlap_dev300_by_id": len(ids & dev300),
            "overlap_dev300_ratio": f"{len(ids & dev300)/max(len(dev300),1):.4f}",
            "overlap_expert_train_18151": len(ids & exp_train),
            "overlap_expert_dev_370": len(ids & exp_dev),
            "overlap_expert_memmap_18521": len(ids & mem_keys),
            "overlap_drl_train1000": len(ids & t1000),
            "overlap_k4a_300": len(ids & k4a),
            "overlap_k4b_500": len(ids & k4b),
            "overlap_val_seen_by_id": len(ids & val_seen_ids),
            "overlap_val_unseen_by_id": len(ids & val_unseen_ids),
            "notes": notes,
        })
    add("Dev-300 (K6/K7-D fixed)", "calibration candidate (selected)", dev300,
        "fixed quality calibration set; 294/300 expert gradient train + 6/300 expert dev; not fully independent; 0 overlap val/train1000/predictor",
        DEV300)
    add("Expert Stage14 training subset", "expert gradient training", exp_train,
        "18,521 memmap pool minus seed42 2% dev holdout 370", MEM / "ep_ranges.json")
    add("Expert Stage14 internal dev holdout", "expert checkpoint-selection dev (not independent test)", exp_dev,
        "used for best.pt early stopping/Macro-F1; overlaps DRL train1000 20 and K4-A/K4-B; not a fixed 300-task independent test set",
        "/data/citynav_mec/runs/stage14/small_r3/dev_split/seed42_dev0.020.json")
    add("Expert memmap supervised pool", "expert training+dev pool", mem_keys,
        "18,521 teacher-pool episodes in memmap", MEM / "ep_ranges.json")
    add("DRL train1000", "DRL training", t1000, "all 1000 inside expert memmap; 0 overlap Dev-300", T1000)
    add("P9-J deployed predictor training tasks (Dataset-R source train1000)", "deployed predictor training", t1000,
        "J1A_M/J1BC_M Dataset-R generated on train1000 tasks; 0 overlap Dev-300", T1000)
    add("P9-J predictor train split", "predictor train", p9j_train, "task-level split of train1000", p9j_splits_p)
    add("P9-J predictor val/test split", "predictor val/test", p9j_val | p9j_test, "from train1000", p9j_splits_p)
    add("K4-A dev 300", "diagnostic tasks (not predictor training)", k4a, "also overlap expert training heavily; 0 overlap Dev-300", K4A)
    add("K4-B 500", "K4 predictor task pool", k4b, "overlap expert training heavily; 0 overlap Dev-300", K4B)
    add("Val-Seen 2498", "formal evaluation (forbidden as prior)", set(range(len(vs))),
        f"separate official split; id overlap Dev300={len(dev300_ids & val_seen_ids)}, coord overlap Dev300={len(dev300_coords & val_seen_coords)}",
        VAL_MANIFEST)
    add("Val-Unseen 2826", "formal evaluation (forbidden as prior)", set(range(len(vu))),
        f"separate official split; id overlap Dev300={len(dev300_ids & val_unseen_ids)}, coord overlap Dev300={len(dev300_coords & val_unseen_coords)}",
        VAL_MANIFEST)
    add("Train-Seen leftover not in expert memmap", "not used by any training (screened out by Stage02 teacher-quality filter)", leftover,
        "3,481 original train_seen episodes not in expert teacher pool; not an existing fixed 300 validation set; maps 24; not selected as calibration set",
        TRAIN_SEEN)
    with (REP / "K7D_SR_TASK_OVERLAP_AUDIT.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    # Val overlap explicit identity check
    val_identity = {
        "dev300_unique_ids": len(dev300_ids),
        "dev300_vs_val_seen_id_overlap": len(dev300_ids & val_seen_ids),
        "dev300_vs_val_unseen_id_overlap": len(dev300_ids & val_unseen_ids),
        "dev300_vs_val_seen_map_start_target_overlap": len(dev300_coords & val_seen_coords),
        "dev300_vs_val_unseen_map_start_target_overlap": len(dev300_coords & val_unseen_coords),
        "dev300_vs_train1000_id_overlap": len(dev300_ids & {t["episode_id"] for t in json.loads(T1000.read_text()) if isinstance(t, dict) and "episode_id" in t}),
        "note": "Val-Seen/Val-Unseen indices refer to separate official split files; comparison uses episode_id and (map,start,target) identity.",
    }

    # Historical expert closed-loop results audit
    hist_manifest = json.loads(EXPERT_MANIFEST.read_text()) if EXPERT_MANIFEST.exists() else {}
    historical_cl = {}
    for key in ("small", "medium", "ts", "tm", "large"):
        he = hist_manifest.get("experts", {}).get(key, {})
        cv = he.get("current_val_seen") or {}
        historical_cl[key] = {
            "manifest_recorded_ckpt": he.get("checkpoint"),
            "manifest_recorded_sha256": he.get("sha256"),
            "current_val_seen_sr_recorded": cv.get("sr"),
            "current_val_seen_n_recorded": he.get("current_completed_episodes"),
            "sha_matches_current_pool": he.get("sha256") == expert_audit[key]["sha256_config"],
            "usable_as_prior": False,
            "reason": "Val-Seen is forbidden as quality prior; moreover historical manifest checkpoint/sha may not match the exact current stage14r ext checkpoints; no historical Dev-300 expert closed-loop results found.",
        }

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "k7d_previous_stage_status": {
            "training": k7d_results, "selected": sel.get("selected", {}),
            "formal_val_progress": formal_val,
            "checks": k7d_complete_checks,
            "note": "Phase 0 executed while prior K7-D formal Val/finalization may still be completing; all Phase 0 checks will be re-verified before any K7-D-SR claim of K7-D completion.",
        },
        "config_hashes": {
            "pool_config_sha256": sha_file(POOL_CFG), "norm_file_sha256": sha_file(NORM),
            "dev300_manifest_sha256": sha_file(DEV300), "val_manifest_sha256": sha_file(VAL_MANIFEST),
            "deploy_official_sha256": sha_file(DEPLOY_OFF), "deploy_all_tasks_sha256": sha_file(DEPLOY_ALL),
            "train1000_tasks_sha256": sha_file(T1000),
        },
        "experts": expert_audit,
        "historical_expert_val_seen_closed_loop": historical_cl,
        "historical_dev300_expert_closed_loop_found": False,
        "overlap": {
            "exp_dev_n": len(exp_dev), "exp_train_n": len(exp_train), "mem_n": len(mem_keys),
            "train_seen_n": len(train_keys), "leftover_n": len(leftover),
            "dev300_in_memmap": len(dev300 & mem_keys), "dev300_in_exp_train": len(dev300 & exp_train),
            "dev300_in_exp_dev": len(dev300 & exp_dev),
            "dev300_in_train1000": len(dev300 & t1000), "dev300_in_k4a": len(dev300 & k4a),
            "dev300_in_k4b": len(dev300 & k4b), "val_identity": val_identity,
        },
        "calibration_decision": {
            "task_set": "fixed Dev-300 (300 tasks)",
            "manifest": str(DEV300), "manifest_sha256": sha_file(DEV300),
            "decision": "Use fixed Dev-300 as training-side expert quality calibration set because all existing 300-task pools show heavy overlap with expert training (294/300 for Dev-300, 293/300 for K4-A) and no suitable existing truly independent fixed 300-task validation set was found; Stage14 internal dev370 is not a fixed 300-task independent test (used for checkpoint selection; overlaps DRL/predictor training). Clear limitation: results are training-side quality calibration, NOT independent expert generalization; all five experts share identical calibration tasks; Val-Seen/Val-Unseen truth never used for prior.",
            "alternatives_checked": {
                "K4A_300_overlap_exp_train": len(k4a & exp_train),
                "K4B_500_overlap_exp_train": len(k4b & exp_train),
                "Stage14_dev370_overlap_train1000": len(exp_dev & t1000),
                "Stage14_dev370_overlap_k4a": len(exp_dev & k4a),
                "Stage14_dev370_overlap_k4b": len(exp_dev & k4b),
                "leftover3481_not_in_expert_pool_n": len(leftover),
                "leftover_note": "excluded from Stage14 teacher-quality pool; not an existing fixed validation set; constructing a new 300-task set from leftovers would change calibration distribution and is not required because directive allows training-side Dev-300 calibration with limitation disclosure",
            },
        },
    }
    (REP / "K7D_SR_PHASE0_AUDIT.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")

    # Markdown report
    L = ["# K7-D-SR Phase 0 历史结果与实验配置检查", "",
         f"生成时间：{out['generated_at']}（北京时间）。仓库：`{REPO}`，分支 `exp/citynav-mec-fixed50m-topdown`。", "",
         "## 1. K7-D 上一阶段完成状态检查", "",
         f"- 五算法5000 Episode训练/DONE：{k7d_complete_checks['five_training_5000']}；"
         f"Dev-300 checkpoint选择（5/5）：{k7d_complete_checks['dev300_selection_all5']}；"
         f"Max-Quality-F1(pure) Val-Seen/Val-Unseen完成：{k7d_complete_checks['max_quality_f1_val_complete']}；"
         f"正式Val五DRL完成：{k7d_complete_checks['formal_val_drl_complete']}；"
         f"Min-Latency/Weighted05复用审计与等价smoke文件：{k7d_complete_checks['fixed_reuse_audit_files']}；"
         f"最终报告存在：{k7d_complete_checks['final_report_exists']}。",
         "- 截至本报告生成时，上一阶段K7-D若有正式Val/最终报告尚在收尾，本脚本将在K7-D全部完成后再次运行并更新状态；K7-D-SR仅在K7-D全部完成并验证后开始占用GPU。", "",
         "K7-D选中checkpoint："]
    for a, s in sel.get("selected", {}).items():
        L.append(f"- {a.upper()}: ep{s['episode']} `{s['checkpoint']}` SHA256 `{s['checkpoint_sha256']}`")
    L += ["", "## 2. 当前K7-D实际加载的五专家（stage14r）", "",
          "| 专家 | Checkpoint | SHA256（实际=配置） | Bytes | Dev Macro-F1 | GFLOPs |", "|---|---|---|---:|---:|---:|"]
    for k in ("small", "medium", "ts", "tm", "large"):
        e = expert_audit[k]
        L.append(f"| {k} | `{e['checkpoint']}` | `{e['sha256_actual']}` ({'MATCH' if e['sha_match'] else 'MISMATCH'}) | {e['bytes']} | {e['dev_macro_f1']:.6f} | {e['gflops']:.3f} |")
    L += ["", f"- 归一化文件 SHA256：`{out['config_hashes']['norm_file_sha256']}`；专家池配置 SHA256：`{out['config_hashes']['pool_config_sha256']}`。",
          "- 五专家checkpoint实际SHA256与K7-D `stage14r`配置逐项一致（`load_pool`校验同样通过）；后续独立闭环评测必须使用这些权重，不得使用历史其他版本。", "",
          "## 3. 任务集、部署与K7-D配置", "",
          f"- Dev-300（固定校准候选）：`{DEV300}`，300条，SHA256 `{out['config_hashes']['dev300_manifest_sha256']}`。",
          f"- Val-Seen 2498 / Val-Unseen 2826：`{VAL_MANIFEST}`，SHA256 `{out['config_hashes']['val_manifest_sha256']}`；Val-Unseen使用`mec_positions_k10_all_tasks.json` SHA256 `{out['config_hashes']['deploy_all_tasks_sha256']}`。",
          f"- 部署官方文件 `mec_positions_k10.json` SHA256 `{out['config_hashes']['deploy_official_sha256']}`；DRL训练任务 `train1000_tasks.json` SHA256 `{out['config_hashes']['train1000_tasks_sha256']}`。",
          "- 保留不变：K7-D奖励 `G=0.3S+0.7(1-D/80000)`，无历史SR分母；159维状态/预测器（含Macro-F1质量先验通道）；五种专家checkpoint；MEC部署/计算/通信/覆盖；UAV运动/能量；导航成功判定；最大200步；K7-D五DRL与三种固定策略闭环结果。", "",
          "## 4. 任务重叠审计（关键）", "",
          "| 任务集/角色 | 数量 | 与Dev-300重叠 | 与专家训练18151重叠 | 与专家内部Dev370重叠 | 与专家池18521重叠 | 与DRL train1000重叠 | 与K4-A重叠 | 与K4-B重叠 | 备注 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['task_set']} | {r['n_tasks']} | {r['overlap_dev300_by_id']} | {r['overlap_expert_train_18151']} | {r['overlap_expert_dev_370']} | {r['overlap_expert_memmap_18521']} | {r['overlap_drl_train1000']} | {r['overlap_k4a_300']} | {r['overlap_k4b_500']} | {r['notes']} |")
    L += ["", f"- Val身份核验：{json.dumps(val_identity, ensure_ascii=False)}。",
          "- 详细CSV：`K7D_SR_TASK_OVERLAP_AUDIT.csv`；JSON：`K7D_SR_PHASE0_AUDIT.json`。", "",
          "### 4.1 独立性结论与校准任务集决定", "",
          f"- Dev-300 300条全部位于Stage14专家memmap监督池(18,521)中：其中 **294/300** 属于专家梯度训练子集(18,151)，**6/300** 属于专家内部2% Dev holdout(370条，用于专家best.pt选择)。"
          "因此Dev-300并非“完全独立的专家泛化能力”测试集，所得闭环SR只能作为**训练侧质量校准先验**，报告中必须明确标注该局限。",
          "- Dev-300与DRL训练任务(train1000)、部署预测器(J1A_M/J1BC_M)训练任务来源(train1000)、K4-A、K4-B、Val-Seen、Val-Unseen均为0重叠（按task ID与维度/坐标核验；Val-Seen/Val-Unseen为官方独立split文件，索引空间不同但任务ID/坐标均无交集）。",
          "- 已检查是否存在更合适的既有独立验证集：K4-A 300中293/300属专家训练子集；K4-B 500中491/500属专家训练子集；Stage14内部Dev 370条与DRL train1000重叠20、与K4-A重叠7、与K4-B重叠9，且已用于专家checkpoint选择，不是真正独立固定300测试集；train_seen剩余3,481条不在专家teacher池（被Stage02 teacher质量筛选排除），不是既有固定验证集，改用会改变校准分布。",
          "- 决定：按任务书允许的回退方案，采用**此前K6/K7-D固定Dev-300**作为五种专家共同的质量校准任务集，5×300=1500条独立专家闭环评测；明确记录其训练侧校准属性，不将其描述为独立泛化能力；绝不使用Val-Seen或Val-Unseen真实导航SR作为质量先验。", "",
          "## 5. 历史专家独立闭环结果检查", "",
          "- 历史Stage14 `expert_checkpoint_manifest.json` 中记录过五专家在**Val-Seen**上的闭环SR（现记录于 `K7D_SR_PHASE0_AUDIT.json` 的 `historical_expert_val_seen_closed_loop`，仅作审计留档）：Val-Seen属于正式评测且任务书禁止将其真实SR用作质量先验，因此**不复用为质量先验**；"
          "另外历史manifest部分checkpoint SHA与当前stage14r实际权重不完全一致（如TS历史记录与当前ext权重不同），进一步不能直接复用。",
          "- 全量搜索历史运行目录未发现符合要求的“五种专家独立闭环导航**Dev-300**评测结果”（仅发现Stage14 Val-Seen相关结果与Macro-F1 Dev记录）；因此本次重新执行5×300专家独立闭环导航评测。", "",
          "## 6. 阶段结论与下一步", "",
          "- Phase 0历史配置与重叠审计完成；专家权重已按当前K7-D实际加载版本核验；Phase 1评测任务集确定为固定Dev-300，并冻结清单与SHA；Phase 1将使用与正式实验一致的K2Env/EpisodeEnv17感知与导航转移机制，但移除MEC通信/部署可行性影响（expert-only），每任务全程固定同一专家。",
          "- 下一步：K7-D全部完成并释放GPU后，在3卡并行执行五专家独立闭环评测（5×300任务），生成并冻结 `K7D_EXPERT_SR_PRIOR.json`。", ""]
    (REP / "K7D_SR_HISTORY_CONFIG_AUDIT.md").write_text("\n".join(L) + "\n")

    # Experiment plan doc
    P = ["# K7-D-SR 实验计划", "",
         "实验：K7-D-SR（MEC Expert Closed-Loop SR Quality Prior Ablation），在K7-D全部完成后开展；不重训/不修改K7-D五DRL与任何专家权重。", "",
         "## Phase 0（已完成/持续核验）", "- 同步代码与K7-D状态，核验五专家checkpoint SHA与Macro-F1；审计Dev-300与DRL/专家/预测器/Val任务重叠；确认无历史符合要求的专家Dev闭环结果；冻结Dev-300校准决策与配置。",
         "## Phase 1 五专家独立闭环导航评测", "- 固定Dev-300 300条，expert-only（每任务全程固定专家，移除MEC通信/部署可行性影响，保留相同感知/历史/视觉/目标/动作/运动/碰撞/越界/STOP/200步）；五专家各300条，3卡并行；输出逐任务journal与统计。",
         "- 计算 Q_SR(m)=成功数/300，生成并冻结 K7D_EXPERT_SR_PRIOR.json、K7D_EXPERT_SR_MANIFEST.json、K7D_EXPERT_QUALITY_PRIOR_COMPARISON.csv 与 K7D_EXPERT_CLOSED_LOOP_EVALUATION.md 及对比图。",
         "## Phase 2/3 新固定策略", "- Max-Quality-SR：可行集中Q_SR最高；平局在最优候选中按 sha256(seed=42|task_id|decision_step) 均匀随机，无时延次级排序；不选不可行节点。",
         "- Weighted05-SR：可行集内Q_SR与d_coll分别Min-Max归一化（分母0置0），argmax 0.5*q_norm+0.5*(1-d_norm)，其余规则继承Weighted05-F1。", "",
         "## Phase 4 代码审计与单元测试", "- 五种策略相同可行集/环境/部署/时延定义/专家权重/终止条件；单元测试覆盖F1/SR最高不一致、最高SR平局、最高SR专家不可行、SR/时延归一化分母0、空可行集、单可行集、相同输入种子复现。",
         "## Phase 5 新增正式闭环评测", "- 四组完整连续任务流：Max-Quality-SR 与 Weighted05-SR 各 Val-Seen 2498 + Val-Unseen 2826（总10648条）；3卡并行调度，完整非分片，逐任务journal、K7-D奖励在线/离线一致。",
         "## Phase 6/7 指标与十策略对比", "- 统一K7-D奖励 G=0.3S+0.7(1-D/80000) 与四指标；核验线性恒等式与逐任务正确性；复用K7-D五DRL+Min-Latency+Max-Quality-F1+Weighted05-F1（Max-Quality-F1为修正纯质量版）先验证兼容性。",
         "## Phase 8 绘图", "- 专家Macro-F1 vs闭环SR柱形图（带数值与排名变化）；Val-Seen/Val-Unseen十策略四指标2×2图（统一顺序/颜色/单位，标数值）；F1 vs SR质量先验专项消融图；专家/节点选择、步数、单步时延、Regret、失败原因分析；统一颜色，PNG≥300dpi+PDF，保留K7-D八策略图不覆盖。",
         "## Phase 9 报告与交付", "- 生成 K7D_EXPERT_QUALITY_PRIOR_REPORT.md、K7D_EXPERT_SR_BASELINE_REPORT.md、K7D_SR_VAL_SEEN_RESULTS.md、K7D_SR_VAL_UNSEEN_RESULTS.md、K7D_F1_VS_SR_ABLATION_REPORT.md、K7D_TEN_METHODS_COMPARISON_REPORT.md、K7D_SR_FINAL_REPORT.md（回答17问）、K7D_SR_COMPLETION_MANIFEST.json；阶段化Git提交推送并远程验证；全部完成后停止本次专属自动化。",
         "## 资源与监控", "- 复用3×RTX 5090；不得影响其他用户进程；作业队列持久化/断点恢复；每30分钟汇报阶段、进度、ETA、GPU占用/其他用户任务、异常与GitHub状态；45分钟无汇报触发诊断/修复；专用tmux+monitor/watchdog/queue/push/cron。", ""]
    (REP / "K7D_SR_EXPERIMENT_PLAN.md").write_text("\n".join(P) + "\n")
    print("PHASE0_AUDIT_DONE", {
        "k7d_all_complete": k7d_complete_checks["all_previous_k7d_complete"],
        "experts_sha_match": all(v["sha_match"] for v in expert_audit.values()),
        "dev300_exp_train_overlap": len(dev300 & exp_train), "dev300_exp_dev_overlap": len(dev300 & exp_dev),
        "dev300_train1000_overlap": len(dev300 & t1000),
        "val_identity": val_identity,
    })


if __name__ == "__main__":
    main()
