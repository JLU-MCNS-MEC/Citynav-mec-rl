#!/usr/bin/env python3
"""Audit historical checkpoint PPO rollout buffers (read-only):
reward decomposition, stored value/logprob verification, exact ppo_update_p9
GAE recomputation, MC return critic errors. No model updates."""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_common as dc

import numpy as np
import torch
from scipy import stats


def complete_chunks(term_flags):
    chunks = []; start = 0
    for i in range(1, len(term_flags) + 1):
        if i == len(term_flags) or term_flags[i - 1]:
            chunks.append((start, i)); start = i
    return chunks


def audit_checkpoint(ep):
    ck, meta = dc.load_checkpoint(int(ep))
    ac = dc.build_actor_critic(ck, device="cpu", requires_grad=False)
    pb = ck.get("ppo_buf") or {}
    raw = pb.get("rows_raw", []) if pb else []
    n = len(raw)
    summary = {
        "checkpoint_episode": int(ep), "checkpoint_path": meta["path"], "checkpoint_sha256": meta["sha256"],
        "buffer_rows": n, "terminal_rows": 0, "complete_episodes": 0, "tail_rows_incomplete": 0,
        "buffer_available": n > 0,
    }
    if n == 0:
        summary.update({"note": "checkpoint saved with empty PPO rollout buffer (post-update clear); historical on-policy rows unavailable"})
        return summary, [], []
    # tensors for forward
    S = torch.as_tensor(np.asarray([r["s"] for r in raw], np.float32), dtype=torch.float32)
    M = torch.as_tensor(np.asarray([r["m"] for r in raw], np.float32), dtype=torch.float32)
    A = torch.as_tensor(np.asarray([int(r["a"]) for r in raw], np.int64), dtype=torch.long)
    with torch.no_grad():
        logits, vals = ac(S)
        p = dc.masked_softmax(logits, M)
        logp_ck = torch.log(p.gather(1, A[:, None]).squeeze(1) + 1e-12).cpu().numpy().astype(np.float64)
        val_ck = vals.cpu().numpy().astype(np.float64)
    stored_val = np.asarray([float(r["val"]) for r in raw], np.float64)
    stored_logp = np.asarray([float(r["logp"]) for r in raw], np.float64)
    rw = np.asarray([float(r["reward"]) for r in raw], np.float64)
    rl = np.asarray([float(r["r_latency"]) for r in raw], np.float64)
    tc = np.asarray([float(r["terminal_comp"]) for r in raw], np.float64)
    dm = np.asarray([float(r["delay_ms"]) for r in raw], np.float64)
    done = np.asarray([bool(r["terminal"]) for r in raw], bool)
    succ = np.asarray([bool(r["success"]) for r in raw], bool)
    T = np.asarray([int(r["n_service"]) for r in raw], np.int64)
    decomp_S = np.zeros(n); decomp_L = np.zeros(n); recon = np.zeros(n); decomp_err = np.zeros(n)
    for i, r in enumerate(raw):
        d = dc.decomp_step(bool(r["terminal"]), bool(r["success"]), int(r["n_service"]),
                           float(r["r_latency"]), float(r["terminal_comp"]), float(r["reward"]))
        decomp_S[i] = d["r_S"]; decomp_L[i] = d["r_L"]; recon[i] = d["reconstructed_reward"]
        decomp_err[i] = abs(recon[i] - rw[i])
    term_idx = np.where(done)[0]
    summary.update({
        "terminal_rows": int(done.sum()), "complete_episodes": int(done.sum()),
        "tail_rows_incomplete": int(n - (term_idx[-1] + 1)) if len(term_idx) else int(n),
        "max_abs_reward_identity_error": float(np.max(np.abs(rw - (rl + tc)))),
        "mean_abs_reward_identity_error": float(np.mean(np.abs(rw - (rl + tc)))),
        "max_abs_decomp_identity_error": float(np.max(decomp_err)),
        "mean_abs_decomp_identity_error": float(np.mean(decomp_err)),
        "decomp_anomaly_count": int(np.sum(decomp_err > 1e-6)),
        "max_abs_stored_val_minus_ckpt_val": float(np.max(np.abs(stored_val - val_ck))) if n else None,
        "mae_stored_val_minus_ckpt_val": float(np.mean(np.abs(stored_val - val_ck))) if n else None,
        "max_abs_stored_logp_minus_ckpt_logp": float(np.max(np.abs(stored_logp - logp_ck))) if n else None,
        "mae_stored_logp_minus_ckpt_logp": float(np.mean(np.abs(stored_logp - logp_ck))) if n else None,
        "stored_val_exact_match_1e-5": bool(np.max(np.abs(stored_val - val_ck)) < 1e-5) if n else None,
        "stored_logp_exact_match_1e-5": bool(np.max(np.abs(stored_logp - logp_ck)) < 1e-5) if n else None,
    })
    # exact ppo_update_p9 chunk GAE recomputation using stored VAL (and separately ckpt val for consistency)
    chunks = complete_chunks([bool(r["terminal"]) for r in raw])
    gamma = float(meta["config"].get("gamma", 1.0)); lam = float(meta["config"].get("ppo_gae_lambda", 0.99))
    adv = np.zeros(n, np.float64)
    delta_arr = np.zeros(n, np.float64)
    for a0, a1 in chunks:
        last_gae = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            r = raw[t]
            if bool(r["terminal"]):
                v_next = 0.0
            elif t == a1 - 1:
                s2 = torch.as_tensor(np.asarray(r["s2"], np.float32)[None], dtype=torch.float32)
                m2 = M[t:t + 1]
                with torch.no_grad():
                    _, vn = ac(s2)
                v_next = float(vn[0])
            else:
                v_next = float(raw[t + 1]["val"])
            delta = float(r["reward"]) + gamma * (0.0 if bool(r["terminal"]) else 1.0) * v_next - float(r["val"])
            last_gae = delta + gamma * lam * (0.0 if bool(r["terminal"]) else 1.0) * last_gae
            delta_arr[t] = delta; adv[t] = last_gae
    # exact buffer-global normalization + clamp as ppo_update_p9
    adv_norm = (adv - adv.mean()) / (adv.std(ddof=0) + 1e-8)
    adv_clip = np.clip(adv_norm, -10.0, 10.0)
    returns = adv + stored_val
    summary.update({
        "gae_lambda_used": lam, "gamma": gamma,
        "gae_raw_mean": float(adv.mean()), "gae_raw_std": float(adv.std(ddof=1)) if n > 1 else 0.0,
        "gae_raw_min": float(adv.min()), "gae_raw_max": float(adv.max()),
        "gae_norm_mean": float(adv_norm.mean()), "gae_norm_std": float(adv_norm.std(ddof=0)),
        "gae_clipped_count_abs_ge_10": int(np.sum(np.abs(adv_norm) >= 10.0)),
        "gae_clipped_ratio": float(np.mean(np.abs(adv_norm) >= 10.0)),
        "returns_mean": float(returns.mean()), "returns_std": float(returns.std(ddof=1)) if n > 1 else 0.0,
        "td_residual_mean": float(delta_arr.mean()), "td_residual_std": float(delta_arr.std(ddof=1)) if n > 1 else 0.0,
    })
    # complete-chunk MC returns and critic error
    mc_rows = []
    for ci, (a0, a1) in enumerate(chunks):
        if not bool(raw[a1 - 1]["terminal"]):
            continue  # incomplete tail; no MC return without future
        G = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            G += float(raw[t]["reward"])
            mc_rows.append({
                "checkpoint_episode": int(ep), "chunk_id": ci, "row_in_buffer": int(t),
                "task_local_step": int(t - a0), "episode_steps": int(a1 - a0),
                "terminal": bool(raw[t]["terminal"]), "success": bool(raw[t]["success"]),
                "original_reward": float(raw[t]["reward"]), "MC_return": float(G),
                "stored_value": float(raw[t]["val"]), "ckpt_value": float(val_ck[t]),
                "td_residual": float(delta_arr[t]), "gae_raw": float(adv[t]),
                "gae_norm_global": float(adv_norm[t]), "gae_clipped_global": float(adv_clip[t]),
                "ppo_value_target": float(adv[t] + stored_val[t]),
                "r_S": float(decomp_S[t]), "r_L": float(decomp_L[t]),
                "G_S_remaining": None, "G_L_remaining": None,
                "stored_logp": float(stored_logp[t]), "ckpt_logp": float(logp_ck[t]),
            })
        # fill remaining decomposition returns for this chunk
    # compute G_S/G_L remaining per chunk properly
    mc_by_idx = {r["row_in_buffer"]: r for r in mc_rows}
    for a0, a1 in chunks:
        if not bool(raw[a1 - 1]["terminal"]): continue
        GS = 0.0; GL = 0.0
        for t in range(a1 - 1, a0 - 1, -1):
            GS += decomp_S[t]; GL += decomp_L[t]
            if t in mc_by_idx:
                mc_by_idx[t]["G_S_remaining"] = float(GS); mc_by_idx[t]["G_L_remaining"] = float(GL)
    if mc_rows:
        G = np.asarray([r["MC_return"] for r in mc_rows], np.float64)
        V = np.asarray([r["stored_value"] for r in mc_rows], np.float64)
        err = V - G
        ev = 1.0 - np.var(err) / np.var(G) if np.var(G) > 1e-15 else None
        summary["mc_complete_chunk_rows"] = len(mc_rows)
        summary["mc_critic_mae"] = float(np.mean(np.abs(err)))
        summary["mc_critic_rmse"] = float(np.sqrt(np.mean(err ** 2)))
        summary["mc_critic_bias_v_minus_g"] = float(np.mean(err))
        summary["mc_critic_ev"] = float(ev) if ev is not None else None
        summary["mc_critic_pearson"] = float(np.corrcoef(V, G)[0, 1]) if len(G) > 1 and np.std(V) > 0 and np.std(G) > 0 else None
    return summary, mc_rows, raw


def main():
    summaries = []; all_mc_rows = []
    for ep in [1000, 2000, 3000, 4000, 5000, 6000]:
        sm, mc, raw = audit_checkpoint(ep)
        summaries.append(sm)
        all_mc_rows.extend(mc)
        print(json.dumps(dc.to_jsonable(sm), ensure_ascii=False), flush=True)
        if ep == 6000 and mc:
            # write compressed per-step ep6000 buffer GAE sample (first 2042 rows; modest size)
            dc.write_csv(DC_TMP := (dc.SERVER / "historical_buffer_ep6000_gae.csv"), mc)
    dc.write_csv(dc.DATA / "historical_rollout_buffer_audit.csv", summaries)
    dc.write_json_atomic(dc.DATA / "historical_rollout_buffer_audit.json", {
        "generated_at": dc.now_bjt(), "summaries": summaries,
        "note": "GAE recomputed strictly following ppo_update_p9 chunk recursion, gamma=1, lambda=cfg['ppo_gae_lambda']=0.99, global unnormalized advantage stats and exact buffer-global normalization/clamp. No parameters updated.",
    })
    dc.write_csv(dc.DATA / "historical_buffer_critic_rows.csv.gz" if False else dc.SERVER / "historical_buffer_critic_rows.csv", all_mc_rows)
    print("DONE", len(summaries), "mc_rows", len(all_mc_rows))


if __name__ == "__main__":
    main()
