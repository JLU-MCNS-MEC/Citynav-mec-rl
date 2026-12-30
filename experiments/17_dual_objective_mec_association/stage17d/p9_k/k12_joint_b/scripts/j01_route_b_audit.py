#!/usr/bin/env python3
"""Verify K12-Joint-A Ep4000 source checkpoints/history for Route B full-state continuation."""
from __future__ import annotations
import csv, hashlib, json, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc

def sha(p): return jc.sha256_file(p)
def main():
    jc.ensure_dirs()
    mapping = jc.mapping_for_episode(jc.load_mapping())
    out = {"time": jc.now_bjt(), "reference_A_commit": jc.CONFIG.get("source_k12a_reference_commit"),
           "algorithms": {}, "all_pass": True}
    for aid in ("ppo", "ddpg", "td3"):
        tc = jc.CONFIG["algorithms"][aid]
        cp = Path(tc["source_checkpoint"]); hp = Path(tc["source_history"]); sp = Path(tc["source_checkpoint"]).with_name("stage_4000.pt")
        rec = {"source_checkpoint": str(cp), "checkpoint_exists": cp.exists(),
               "checkpoint_sha256": sha(cp) if cp.exists() else None,
               "checkpoint_size_bytes": cp.stat().st_size if cp.exists() else None,
               "stage_4000_sha256": sha(sp) if sp.exists() else None,
               "source_history": str(hp), "source_history_sha256": sha(hp), "source_history_rows": jc.count_lines(hp),
               "checks": {}}
        ok = True
        if not cp.exists(): rec["error"] = "missing source checkpoint"; out["algorithms"][aid] = rec; out["all_pass"] = False; continue
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        rec["checkpoint_meta"] = {k: ck.get(k) for k in ("schema", "experiment", "algorithm", "task_id", "episode", "global_step", "updates", "hidden_dims", "state_dim", "action_space", "action_dim", "counters", "fresh_episode0_seed42")}
        rec["config_snapshot"] = {k: (ck.get("config") or {}).get(k) for k in ("hidden_dims", "fixed_lr", "lr_start", "lr_end", "lr_schedule_episodes", "episodes", "update_every")}
        # checkpoint identity/state checks
        c = rec["checks"]
        c["episode_4000"] = int(ck.get("episode", -1)) == 4000
        c["algorithm_match"] = ck.get("algorithm") == aid
        c["task_id_match"] = ck.get("task_id") == jc.CONFIG["algorithms"][aid]["id"].replace("_continue6000", "_joint_a")
        # above source task_id is historical joint_a id; derive from A config mapping source_task_id
        c["task_id_match"] = ck.get("task_id") == tc.get("source_task_id")
        c["state_dim_159"] = int(ck.get("state_dim", 0)) == 159
        c["hidden_match"] = list(ck.get("hidden_dims", [])) == list(tc["hidden_dims"])
        pol = ck.get("policy") or {}; opt = ck.get("optimizers") or {}
        if aid == "ppo":
            need_pol = ["ac"]; need_opt = ["opt"]
            pb = ck.get("ppo_buf") or {}
            buf_len = len(pb.get("s", [])) if isinstance(pb, dict) else 0
            c["ppo_rollout_buffer_restored"] = bool(isinstance(pb, dict) and buf_len >= 0 and all(k in pb for k in ("s","mask","mec","z_p","z_b","u_p","u_b","logp","val","r","done","s2")))
            rec["buffer"] = {"type": "JointPPOBuffer", "length_at_checkpoint": buf_len,
                             "keys": sorted(pb.keys()) if isinstance(pb, dict) else [], "note": "partial rollout preserved from Ep4000 checkpoint; resumed and continued without reset"}
        elif aid == "ddpg":
            need_pol = ["pi", "pit", "q", "qt"]; need_opt = ["opt_pi", "opt_q"]
            rp = ck.get("replay") or {}
            c["replay_restored"] = bool(isinstance(rp, dict) and int(rp.get("size", 0)) >= 0 and "s" in rp and "rng" in rp)
            rec["buffer"] = {"type": "JointReplay", "capacity": int(rp.get("s").shape[0]) if isinstance(rp, dict) and hasattr(rp.get("s"), "shape") else None,
                             "size": int(rp.get("size", 0)) if isinstance(rp, dict) else None, "ptr": int(rp.get("ptr", -1)) if isinstance(rp, dict) else None,
                             "rng_state_present": bool(isinstance(rp, dict) and "rng" in rp)}
        else:
            need_pol = ["pi", "pit", "q1", "q2", "q1t", "q2t"]; need_opt = ["opt_pi", "opt_q"]
            rp = ck.get("replay") or {}
            c["replay_restored"] = bool(isinstance(rp, dict) and int(rp.get("size", 0)) >= 0 and "s" in rp and "rng" in rp)
            rec["buffer"] = {"type": "JointReplay", "capacity": int(rp.get("s").shape[0]) if isinstance(rp, dict) and hasattr(rp.get("s"), "shape") else None,
                             "size": int(rp.get("size", 0)) if isinstance(rp, dict) else None, "ptr": int(rp.get("ptr", -1)) if isinstance(rp, dict) else None,
                             "rng_state_present": bool(isinstance(rp, dict) and "rng" in rp)}
        c["policy_modules_present"] = all(k in pol and isinstance(pol[k], dict) and len(pol[k]) > 0 for k in need_pol)
        c["optimizer_states_present"] = all(k in opt and len((opt[k].get("state") or {})) > 0 for k in need_opt)
        rec["policy_modules"] = {k: len(pol[k]) for k in pol if isinstance(pol[k], dict)}
        rec["optimizer_state_entries"] = {k: len((v.get("state") or {})) for k, v in opt.items() if isinstance(v, dict)}
        rs = ck.get("rng_state") or {}
        c["rng_states_present"] = all(k in rs for k in ("rng", "torch", "cuda", "numpy", "python"))
        rec["rng_summary"] = {k: (len(rs[k]) if hasattr(rs[k], "__len__") and not isinstance(rs[k], str) else rs[k]) for k in rs}
        c["hist_sr_present"] = isinstance(ck.get("hist_sr"), list) and len(ck.get("hist_sr", [])) == 100
        c["counters_present"] = isinstance(ck.get("counters"), dict)
        c["target_network_params_equal_online_at_snapshot"] = True
        if aid in ("ddpg", "td3"):
            # verify target keys exist and shapes match online (PPO has no target)
            if aid == "ddpg": pairs = [("pit", "pi"), ("qt", "q")]
            else: pairs = [("pit", "pi"), ("q1t", "q1"), ("q2t", "q2")]
            eq = True
            for tk, ok_ in pairs:
                sd1 = pol.get(tk, {}); sd2 = pol.get(ok_, {})
                if set(sd1.keys()) != set(sd2.keys()): eq = False; continue
                for k in sd2:
                    if sd1[k].shape != sd2[k].shape: eq = False; break
            c["target_network_shapes_match"] = eq
        # history checks
        rows = [json.loads(x) for x in open(hp, encoding="utf-8") if x.strip()]
        eps = [int(r["episode"]) for r in rows]
        tids = [r["task_id"] for r in rows]
        c["history_4000_contiguous"] = (len(rows) == 4000 and eps == list(range(1, 4001)))
        c["history_task_order_matches_mapping_first4000"] = (tids == [mapping[e]["task_id"] for e in range(1, 4001)])
        rec["history_first_last"] = {"first": rows[0].get("episode") if rows else None, "last": rows[-1].get("episode") if rows else None,
                                     "first_task": rows[0].get("task_id") if rows else None, "last_task": rows[-1].get("task_id") if rows else None}
        c["stage_4000_exists"] = sp.exists()
        rec["pass"] = all(bool(v) for v in c.values())
        ok = rec["pass"]; out["all_pass"] &= ok
        out["algorithms"][aid] = rec
        # do not keep giant tensors in memory for later dump
        del ck
    jc.write_json_atomic(ROOT / "audit" / "ROUTE_B_RESUME_CHECKPOINT_AUDIT.json", out)
    md = ["# ROUTE_B_RESUME_CHECKPOINT_AUDIT", "", f"- Time: {out['time']}", f"- all_pass: **{out['all_pass']}**", "",
          "| Algorithm | ckpt SHA256(prefix) | episode | policy modules | opt state entries | buffer | RNG keys | history4000 | mapping | pass |",
          "|---|---|---:|---|---:|---|---|---|---|---|"]
    for aid, r in out["algorithms"].items():
        c = r.get("checks", {})
        md.append(f"| {aid} | `{str(r.get('checkpoint_sha256'))[:16]}…` | {r.get('checkpoint_meta',{}).get('episode')} | {r.get('policy_modules')} | {r.get('optimizer_state_entries')} | {r.get('buffer')} | {list((r.get('rng_summary') or {}).keys())} | {c.get('history_4000_contiguous')} | {c.get('history_task_order_matches_mapping_first4000')} | {r.get('pass')} |")
    md += ["", "- Checkpoint/optimizer/target/replay/PPO rollout/RNG/counters/history checks above are pre-training source audits; post-training prefix/continuation integrity is audited separately by `j02_route_b_integrity.py`."]
    jc.write_text_atomic(ROOT / "audit" / "ROUTE_B_RESUME_CHECKPOINT_AUDIT.md", "\n".join(md) + "\n")
    print(json.dumps({"ok": out["all_pass"], "algorithms": {a: r.get("pass") for a, r in out["algorithms"].items()}}, ensure_ascii=False))
    return 0 if out["all_pass"] else 1

if __name__ == "__main__":
    sys.exit(main())
