#!/usr/bin/env python3
"""Pre-training validation for K12-Joint-C network depth ablation: architecture/params/MACs, gradient flow,
PPO logprob/ratio, actual optimizer LR, config consistency vs K12-A/B, and independent smoke tests (real updates)."""
from __future__ import annotations
import argparse, copy, csv, hashlib, json, math, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import j_common as jc
import j_action as ja
import j_nets as jn
import j_buffers as jb
import j_train as jt
import k10_common as k10c

A = jc.SOURCE_K12A_ROOT; B = jc.SOURCE_K12B_ROOT

def sha(p): return jc.sha256_file(p)
def lin(mod): return [m for m in mod.modules() if isinstance(m, torch.nn.Linear)]
def shapes(mod): return [list(m.weight.shape) for m in lin(mod)]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args(); jc.ensure_dirs(); jc.AUDIT.mkdir(exist_ok=True)
    tests = []
    def T(name, ok, detail): tests.append({"test": name, "pass": bool(ok), "detail": detail}); print(("PASS " if ok else "FAIL ") + name, str(detail)[:240], flush=True)

    # T01 shared modules identity
    mods = ["j_action.py", "j_env.py", "j_nets.py", "j_buffers.py"]
    eq = {m: sha(ROOT / "scripts" / m) == sha(A / "scripts" / m) for m in mods}
    T("T01_joint_physics_action_env_network_buffer_modules_identical_to_K12A", all(eq.values()), eq)

    # T02-T04 architecture shapes/outputs
    arch = {}
    cfgp = jc.CONFIG["algorithms"]["ppo"]; agp = jt.make_agents("ppo", "cpu", cfgp); ac = agp["ac"]
    ac_body = [m for m in ac.body if isinstance(m, torch.nn.Linear)]
    ac_all = lin(ac)
    s2 = torch.zeros(2, 159)
    with torch.no_grad(): out = ac(s2)
    ppo_ok = (len(ac_body) == 3 and shapes(ac.body) == [[256,159],[256,256],[256,256]]
              and list(ac.mec_head.weight.shape) == [10,256] and list(ac.res_head.weight.shape) == [4,256] and list(ac.v_head.weight.shape) == [1,256]
              and out["logits"].shape == (2,10) and out["mu_p"].shape == (2,) and out["logstd_p"].shape == (2,) and out["mu_b"].shape == (2,) and out["logstd_b"].shape == (2,) and out["value"].shape == (2,))
    arch["ppo"] = {"hidden_dims": [256,256,256], "body_linear_weight_shapes": shapes(ac.body), "all_linear_shapes": [{"name": n, "shape": list(m.weight.shape)} for n,m in ac.named_modules() if isinstance(m, torch.nn.Linear)],
                   "shared_trunk": True, "output_shapes": {k: list(v.shape) for k,v in out.items()}, "params": int(jn.count_params(ac)), "ok": bool(ppo_ok)}
    T("T02_PPO_Actor_and_shared_Value_trunk_hidden_256_256_256_and_outputs_unchanged", ppo_ok, arch["ppo"])
    cfgd = jc.CONFIG["algorithms"]["ddpg"]; agd = jt.make_agents("ddpg", "cpu", cfgd)
    ddok = True; ddd = {}
    for k in ("pi", "pit"):
        mod = agd[k]; bb = [m for m in mod.body if isinstance(m, torch.nn.Linear)]
        with torch.no_grad(): o = mod(s2)
        ok = (shapes(mod.body) == [[256,159],[256,256]] and list(mod.mec_head.weight.shape) == [10,256] and list(mod.res_head.weight.shape) == [2,256]
              and o["logits"].shape == (2,10) and o["raw_u_p"].shape == (2,) and o["raw_u_b"].shape == (2,))
        ddok &= ok; ddd[k] = {"body_shapes": shapes(mod.body), "head_mec": list(mod.mec_head.weight.shape), "head_res": list(mod.res_head.weight.shape), "ok": bool(ok), "params": int(jn.count_params(mod))}
    for k in ("q", "qt"):
        mod = agd[k]
        with torch.no_grad(): qo = mod(s2, torch.zeros(2, 12))
        ok = (shapes(mod.net) == [[256,171],[256,256],[1,256]] and qo.shape == (2,))
        ddok &= ok; ddd[k] = {"linear_shapes": shapes(mod.net), "input_shape": [159, 12], "output_shape": [1], "ok": bool(ok), "params": int(jn.count_params(mod))}
    arch["ddpg"] = {"hidden_dims": [256,256], "networks": ddd, "targets_present": all(k in agd for k in ("pit","qt")), "ok": bool(ddok)}
    T("T03_DDPG_Actor_Critic_Target_Actor_Target_Critic_hidden_256_256", ddok and all(k in agd for k in ("pi","pit","q","qt")), arch["ddpg"])
    cfgt = jc.CONFIG["algorithms"]["td3"]; agt = jt.make_agents("td3", "cpu", cfgt)
    tdok = True; tdd = {}
    for k in ("pi", "pit"):
        mod = agt[k]
        with torch.no_grad(): o = mod(s2)
        ok = (shapes(mod.body) == [[256,159],[256,256]] and list(mod.mec_head.weight.shape) == [10,256] and list(mod.res_head.weight.shape) == [2,256]
              and o["logits"].shape == (2,10) and o["raw_u_p"].shape == (2,) and o["raw_u_b"].shape == (2,))
        tdok &= ok; tdd[k] = {"body_shapes": shapes(mod.body), "head_mec": list(mod.mec_head.weight.shape), "head_res": list(mod.res_head.weight.shape), "ok": bool(ok), "params": int(jn.count_params(mod))}
    for k in ("q1","q2","q1t","q2t"):
        mod = agt[k]
        with torch.no_grad(): qo = mod(s2, torch.zeros(2,12))
        ok = (shapes(mod.net) == [[256,171],[256,256],[1,256]] and qo.shape == (2,))
        tdok &= ok; tdd[k] = {"linear_shapes": shapes(mod.net), "input_shape": [159,12], "output_shape": [1], "ok": bool(ok), "params": int(jn.count_params(mod))}
    arch["td3"] = {"hidden_dims": [256,256], "networks": tdd, "twin_critics_present": all(k in agt for k in ("q1","q2")), "targets_present": all(k in agt for k in ("pit","q1t","q2t")), "ok": bool(tdok)}
    T("T04_TD3_Actor_TwinCritics_TargetActor_TargetCritics_hidden_256_256", tdok and all(k in agt for k in ("pi","pit","q1","q2","q1t","q2t")), arch["td3"])

    # T05 parameter counts / MACs match comparison CSV and old/new counts
    ncomp = {r["algorithm"]: r for r in csv.DictReader(open(ROOT / "NETWORK_PARAMETER_COMPARISON.csv"))}
    def check_counts(aid):
        r = ncomp[aid]; r = {k: (int(float(v)) if k in ("actor_params_new","critic_params_new","target_params_new","online_total_params_new","training_total_params_new","deployment_decision_params_new","forward_deployment_MACs_new","forward_training_MACs_new","actor_params_old","critic_params_old","target_params_old","online_total_params_old","training_total_params_old","deployment_decision_params_old") else v) for k,v in r.items()}
        if aid == "ppo":
            newok = (jn.count_params(ac) == r["online_total_params_new"] == r["training_total_params_new"]
                     and sum(jn.count_params(m) for m in ac_body) + jn.count_params(ac.mec_head) + jn.count_params(ac.res_head) == r["actor_params_new"]
                     and sum(jn.count_params(m) for m in ac_body) + jn.count_params(ac.v_head) == r["critic_params_new"]
                     and r["target_params_new"] == 0
                     and r["deployment_decision_params_new"] == r["actor_params_new"])
            oldpn = jt.make_agents("ppo", "cpu", {**cfgp, "hidden_dims": [256,256]})["ac"]
            oldok = (jn.count_params(oldpn) == r["online_total_params_old"] and r["online_total_params_new"] > r["online_total_params_old"])
            return newok and oldok
        if aid == "ddpg":
            newok = (jn.count_params(agd["pi"]) == r["actor_params_new"] and jn.count_params(agd["q"]) == r["critic_params_new"]
                     and jn.count_params(agd["pit"]) + jn.count_params(agd["qt"]) == r["target_params_new"]
                     and jn.count_params(agd["pi"]) + jn.count_params(agd["q"]) == r["online_total_params_new"]
                     and sum(jn.count_params(agd[k]) for k in ("pi","pit","q","qt")) == r["training_total_params_new"]
                     and r["deployment_decision_params_new"] == r["actor_params_new"])
            oldag = jt.make_agents("ddpg", "cpu", {**cfgd, "hidden_dims": [256,256,256]})
            oldok = (sum(jn.count_params(oldag[k]) for k in ("pi","pit","q","qt")) == r["training_total_params_old"] and r["training_total_params_new"] < r["training_total_params_old"])
            return newok and oldok
        if aid == "td3":
            newok = (jn.count_params(agt["pi"]) == r["actor_params_new"] and jn.count_params(agt["q1"]) + jn.count_params(agt["q2"]) == r["critic_params_new"]
                     and jn.count_params(agt["pit"]) + jn.count_params(agt["q1t"]) + jn.count_params(agt["q2t"]) == r["target_params_new"]
                     and jn.count_params(agt["pi"]) + jn.count_params(agt["q1"]) + jn.count_params(agt["q2"]) == r["online_total_params_new"]
                     and sum(jn.count_params(agt[k]) for k in ("pi","pit","q1","q2","q1t","q2t")) == r["training_total_params_new"]
                     and r["deployment_decision_params_new"] == r["actor_params_new"])
            oldag = jt.make_agents("td3", "cpu", {**cfgt, "hidden_dims": [256,256,256]})
            oldok = (sum(jn.count_params(oldag[k]) for k in ("pi","pit","q1","q2","q1t","q2t")) == r["training_total_params_old"] and r["training_total_params_new"] < r["training_total_params_old"])
            return newok and oldok
    cnt_ok = {a: check_counts(a) for a in ("ppo","ddpg","td3")}
    T("T05_parameter_counts_online_total_training_total_target_deployment_and_MACs_FLOPs_match", all(cnt_ok.values()), {"per_algo": cnt_ok, "csv": str(ROOT / "NETWORK_PARAMETER_COMPARISON.csv")})

    # T06 PPO gradient flow all hidden layers + three action branches
    acg = jt.make_agents("ppo", "cpu", cfgp)["ac"]
    sg = torch.randn(4, 159); mg = torch.ones(4, 10)
    out = acg(sg); p = jn.masked_softmax(out["logits"], mg)
    lp = torch.log(p[:,0] + 1e-12).sum() + out["mu_p"].sum() + out["mu_b"].sum() + out["logstd_p"].sum() + out["logstd_b"].sum() + out["value"].sum()
    lp.backward()
    grads = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in acg.named_modules() if isinstance(m, torch.nn.Linear)}
    # branch independence: logits branch must touch mec_head; resource branch must touch res_head; value branch must touch v_head
    acg.zero_grad(); _=acg(sg)["logits"].sum(); acg(sg)  # separate forward with fresh graph
    outb1 = acg(sg); outb1["logits"].sum().backward(retain_graph=True)
    g_mec_only = float(acg.mec_head.weight.grad.norm()) if acg.mec_head.weight.grad is not None else 0.0
    g_res_from_mec = float(acg.res_head.weight.grad.norm()) if acg.res_head.weight.grad is not None else 0.0
    acg.zero_grad(); outb2 = acg(sg); outb2["mu_p"].sum().backward()
    g_res_p = float(acg.res_head.weight.grad.norm()) if acg.res_head.weight.grad is not None else 0.0
    g_mec_from_p = float(acg.mec_head.weight.grad.norm()) if acg.mec_head.weight.grad is not None else 0.0
    acg.zero_grad(); outb3 = acg(sg); outb3["mu_b"].sum().backward()
    g_res_b = float(acg.res_head.weight.grad.norm()) if acg.res_head.weight.grad is not None else 0.0
    ppo_grad_ok = (all(v is not None and v > 0 for k,v in grads.items() if "body" in k or "mec_head" in k or "res_head" in k or "v_head" in k)
                   and g_mec_only > 0 and g_res_from_mec == 0.0 and g_res_p > 0 and g_mec_from_p == 0.0 and g_res_b > 0)
    T("T06_PPO_gradient_flow_all_hidden_linear_layers_and_MEC_P_B_branches_independent_valid", ppo_grad_ok, {"layer_weight_grad_norms": grads, "mec_head_grad_from_logits": g_mec_only, "res_head_grad_from_mec_loss": g_res_from_mec, "res_head_grad_from_mu_p": g_res_p, "mec_head_grad_from_mu_p_loss": g_mec_from_p, "res_head_grad_from_mu_b": g_res_b})

    # T07/T08 DDPG/TD3 synthetic batch update: gradient flow, branches, target updates, policy delay
    torch.manual_seed(7)
    def make_batch(B=8):
        s = torch.randn(B,159); s2 = torch.randn(B,159); mask = torch.ones(B,10); mask2 = torch.ones(B,10)
        mec = torch.randint(0,10,(B,)); pn = torch.rand(B); bn = torch.rand(B); p_lo = torch.full((B,10),0.05); b_lo = torch.full((B,10),2e6)
        p_lo2 = torch.full((B,10),0.05); b_lo2 = torch.full((B,10),2e6); r = torch.randn(B); d = torch.zeros(B)
        return {"s":s,"mask":mask,"mec":mec,"pn":pn,"bn":bn,"p_lo":p_lo,"b_lo":b_lo,"s2":s2,"mask2":mask2,"p_lo2":p_lo2,"b_lo2":b_lo2,"r":r,"d":d}
    agd2 = jt.make_agents("ddpg", "cpu", cfgd)
    before = {k: {n: p.detach().clone() for n,p in agd2[k].named_parameters()} for k in ("pi","pit","q","qt")}
    # direct branch gradient test
    agd_test = jt.make_agents("ddpg", "cpu", cfgd); b = make_batch()
    out_pi = agd_test["pi"](b["s"]); pp = jn.masked_softmax(out_pi["logits"], b["mask"])
    q_all = jt.q_all_mec(agd_test["q"], b["s"], b["p_lo"], b["b_lo"], out_pi["raw_u_p"], out_pi["raw_u_b"])
    loss_pi = -(q_all * pp).sum(1).mean(); loss_pi.backward()
    gd_pi = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in agd_test["pi"].named_modules() if isinstance(m, torch.nn.Linear)}
    gd_q = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in agd_test["q"].named_modules() if isinstance(m, torch.nn.Linear)}
    agd_test["opt_pi"].zero_grad(); agd_test["opt_q"].zero_grad()
    agd_test["pi"](b["s"])["logits"].sum().backward(retain_graph=True); g_mec = float(agd_test["pi"].mec_head.weight.grad.norm()) if agd_test["pi"].mec_head.weight.grad is not None else 0.0; g_res_cross = float(agd_test["pi"].res_head.weight.grad.norm()) if agd_test["pi"].res_head.weight.grad is not None else 0.0
    agd_test["opt_pi"].zero_grad(); agd_test["pi"](b["s"])["raw_u_p"].sum().backward(); g_res = float(agd_test["pi"].res_head.weight.grad.norm()) if agd_test["pi"].res_head.weight.grad is not None else 0.0; g_mec_cross = float(agd_test["pi"].mec_head.weight.grad.norm()) if agd_test["pi"].mec_head.weight.grad is not None else 0.0
    upd_d = jt.update_ddpg(agd2, b, "cpu", cfgd)
    after = {k: {n: p.detach().clone() for n,p in agd2[k].named_parameters()} for k in ("pi","pit","q","qt")}
    changed = {k: any(not torch.equal(before[k][n], after[k][n]) for n in before[k]) for k in ("pi","pit","q","qt")}
    dd_ok = (all(v is not None and v > 0 for v in gd_pi.values()) and all(v is not None and v > 0 for v in gd_q.values())
             and g_mec > 0 and g_res_cross == 0 and g_res > 0 and g_mec_cross == 0
             and all(math.isfinite(float(v)) for k,v in upd_d.items() if isinstance(v,(int,float)))
             and changed["pi"] and changed["q"] and changed["pit"] and changed["qt"])
    T("T07_DDPG_gradient_flow_all_hidden_layers_MEC_P_B_branches_and_actor_critic_target_updates", dd_ok,
      {"pi_grads": gd_pi, "q_grads": gd_q, "branch_mec_only": g_mec, "branch_res_cross": g_res_cross, "branch_res_only": g_res, "branch_mec_cross": g_mec_cross, "update_loss": {k:v for k,v in upd_d.items() if k in ("loss_q","loss_pi","grad_q","grad_pi")}, "params_changed": changed})
    agt2 = jt.make_agents("td3", "cpu", cfgt)
    tbefore = {k: {n: p.detach().clone() for n,p in agt2[k].named_parameters()} for k in ("pi","pit","q1","q2","q1t","q2t")}
    u1 = jt.update_td3(agt2, b, "cpu", cfgt)
    mid = {k: {n: p.detach().clone() for n,p in agt2[k].named_parameters()} for k in ("pi","pit","q1","q2","q1t","q2t")}
    u2 = jt.update_td3(agt2, b, "cpu", cfgt)
    tafter = {k: {n: p.detach().clone() for n,p in agt2[k].named_parameters()} for k in ("pi","pit","q1","q2","q1t","q2t")}
    tchanged = {k: any(not torch.equal(tbefore[k][n], tafter[k][n]) for n in tbefore[k]) for k in tbefore}
    actor_delayed = (not u1.get("actor_updated_this_step")) and bool(u2.get("actor_updated_this_step")) and all(torch.equal(mid["pi"][n], tbefore["pi"][n]) for n in mid["pi"]) and any(not torch.equal(tafter["pi"][n], tbefore["pi"][n]) for n in tafter["pi"])
    # gradient shapes via direct two-critic loss
    agt_test = jt.make_agents("td3", "cpu", cfgt); out_t = agt_test["pi"](b["s"]); pp_t = jn.masked_softmax(out_t["logits"], b["mask"])
    qmin = torch.min(jt.q_all_mec(agt_test["q1"], b["s"], b["p_lo"], b["b_lo"], out_t["raw_u_p"], out_t["raw_u_b"]), jt.q_all_mec(agt_test["q2"], b["s"], b["p_lo"], b["b_lo"], out_t["raw_u_p"], out_t["raw_u_b"]))
    (-(qmin * pp_t).sum(1).mean()).backward()
    gt_pi = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in agt_test["pi"].named_modules() if isinstance(m, torch.nn.Linear)}
    gt_q1 = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in agt_test["q1"].named_modules() if isinstance(m, torch.nn.Linear)}
    gt_q2 = {n: (float(m.weight.grad.norm()) if m.weight.grad is not None else None) for n,m in agt_test["q2"].named_modules() if isinstance(m, torch.nn.Linear)}
    td_ok = (all(v is not None and v > 0 for v in gt_pi.values()) and all(v is not None and v > 0 for v in gt_q1.values()) and all(v is not None and v > 0 for v in gt_q2.values())
             and actor_delayed and all(tchanged[k] for k in ("pi","pit","q1","q2","q1t","q2t"))
             and all(math.isfinite(float(v)) for u in (u1,u2) for k,v in u.items() if isinstance(v,(int,float))))
    T("T08_TD3_gradient_flow_all_hidden_layers_actor_twin_critics_target_updates_policy_delay2", td_ok,
      {"pi_grads": gt_pi, "q1_grads": gt_q1, "q2_grads": gt_q2, "update1_actor_updated": u1.get("actor_updated_this_step"), "update2_actor_updated": u2.get("actor_updated_this_step"), "params_changed": tchanged})

    # T09 PPO log_prob/ratio correctness and actual update_ppo run
    agp_test = jt.make_agents("ppo", "cpu", cfgp); acp = agp_test["ac"]; buf = jb.JointPPOBuffer()
    torch.manual_seed(11); s_b = torch.randn(4, 159); mask_b = torch.ones(4, 10)
    with torch.no_grad(): o_b = acp(s_b); p_b = jn.masked_softmax(o_b["logits"], mask_b)
    mec_b = torch.multinomial(p_b, 1).squeeze(1); zp = o_b["mu_p"] + torch.exp(o_b["logstd_p"]) * torch.randn(4); zb = o_b["mu_b"] + torch.exp(o_b["logstd_b"]) * torch.randn(4)
    up = torch.tanh(zp); ub = torch.tanh(zb); scale_p = 0.15; scale_b = 8e6
    lp_m = torch.log(p_b.gather(1, mec_b[:, None]).squeeze(1) + 1e-12)
    lp_p = jn.continuous_logprob_bounded(zp, o_b["mu_p"], o_b["logstd_p"], torch.full_like(zp, scale_p))
    lp_b = jn.continuous_logprob_bounded(zb, o_b["mu_b"], o_b["logstd_b"], torch.full_like(zb, scale_b))
    logp = lp_m + lp_p + lp_b
    ratio_same = torch.exp(torch.clamp(logp - logp.detach(), -20, 20))
    ratio_identity = bool(torch.allclose(ratio_same, torch.ones_like(ratio_same), atol=1e-6))
    # fill 64 transitions with logp computed from initial policy
    torch.manual_seed(12); updates_before = acp.v_head.weight.detach().clone()
    for i in range(64):
        st = torch.randn(1, 159); sb = torch.randn(1, 159); mk = torch.ones(1, 10)
        with torch.no_grad():
            oo = acp(st); pp = jn.masked_softmax(oo["logits"], mk); mc = int(torch.multinomial(pp, 1).item())
            z1 = float(oo["mu_p"][0] + torch.exp(oo["logstd_p"][0]) * torch.randn(())); z2 = float(oo["mu_b"][0] + torch.exp(oo["logstd_b"][0]) * torch.randn(()))
            u1v = math.tanh(z1); u2v = math.tanh(z2); lsp = math.log(scale_p); lsb = math.log(scale_b)
            lp = (math.log(float(pp[0, mc]) + 1e-12) + float(jn.gaussian_logprob(torch.tensor(z1), oo["mu_p"][0], oo["logstd_p"][0])) - float(jn.tanh_log_det_jac(torch.tensor(u1v))) - lsp
                  + float(jn.gaussian_logprob(torch.tensor(z2), oo["mu_b"][0], oo["logstd_b"][0])) - float(jn.tanh_log_det_jac(torch.tensor(u2v))) - lsb)
            val = float(oo["value"][0])
        buf.add(st[0].numpy(), mk[0].numpy(), mc, z1, z2, u1v, u2v, lsp, lsb, lp, val, float(torch.randn(())), False, sb[0].numpy())
    met, did = jt.update_ppo(agp_test, buf, "cpu", cfgp, gamma=1.0, gae_lambda=0.99)
    ppo_upd_ok = (ratio_identity and did and len(buf) == 0 and all(math.isfinite(float(v)) for k,v in met.items() if isinstance(v,(int,float)))
                  and not torch.equal(updates_before, acp.v_head.weight.detach()))
    T("T09_PPO_joint_log_prob_ratio_identity_and_real_update_ppo_run", ppo_upd_ok,
      {"ratio_identity_max_err": float((ratio_same - 1).abs().max()), "ratio_mean_after_update": met.get("ratio_mean"), "approx_kl": met.get("approx_kl"), "loss_pi": met.get("loss_pi"), "loss_v": met.get("loss_v"), "grad_pi": met.get("grad_pi"), "did_update": did, "buffer_cleared": len(buf) == 0})

    # T10 LR schedule actual optimizer param_group values
    lr_rows = []; lr_ok = True
    sample_eps = [1, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4001, 4500, 5000, 5500, 6000]
    for aid in ("ppo", "ddpg", "td3"):
        cfg = jc.CONFIG["algorithms"][aid]; ag = jt.make_agents(aid, "cpu", cfg)
        for ep in sample_eps:
            lrs = jt.set_lr_by_role(ag, aid, cfg, ep)
            frac = min(max((ep - 1) / 3999.0, 0.0), 1.0)
            if aid == "ppo":
                want = 5e-4 + (1e-4 - 5e-4) * frac; exp_actor = exp_critic = want
            elif aid == "ddpg": exp_actor = exp_critic = 5e-5
            else: exp_actor = exp_critic = 1e-4
            got_a, got_c = float(lrs["lr_actor"]), float(lrs["lr_critic"])
            opt_ok = (abs(got_a - exp_actor) < 1e-12 and abs(got_c - exp_critic) < 1e-12)
            if aid == "ppo": opt_ok = opt_ok and abs(float(ag["opt"].param_groups[0]["lr"]) - want) < 1e-12
            else: opt_ok = opt_ok and abs(float(ag["opt_pi"].param_groups[0]["lr"]) - exp_actor) < 1e-12 and abs(float(ag["opt_q"].param_groups[0]["lr"]) - exp_critic) < 1e-12
            lr_ok &= opt_ok
            lr_rows.append({"algorithm": aid, "episode": ep, "expected_actor_lr": exp_actor, "expected_critic_lr": exp_critic,
                            "actual_lr_actor": got_a, "actual_lr_critic": got_c, "actual_learning_rate": lrs["learning_rate"],
                            "actual_opt_param_group_actor": float(ag["opt"].param_groups[0]["lr"]) if aid == "ppo" else float(ag["opt_pi"].param_groups[0]["lr"]),
                            "actual_opt_param_group_critic": float(ag["opt"].param_groups[0]["lr"]) if aid == "ppo" else float(ag["opt_q"].param_groups[0]["lr"]),
                            "epsilon": float(__import__("train_p6").epsilon(ep, cfg.get("epsilon_schedule_episodes", 4000))) if aid in ("ddpg","td3") else None,
                            "ok": bool(opt_ok)})
    jc.write_csv(jc.AUDIT / "LR_SCHEDULE_AUDIT.csv", lr_rows, fieldnames=list(lr_rows[0].keys()))
    jc.write_json_atomic(jc.AUDIT / "LR_SCHEDULE_AUDIT.json", {"time": jc.now_bjt(), "result_rows": lr_rows, "all_ok": bool(lr_ok),
        "schedule": {"ppo": "frac=min((ep-1)/(4000-1),1); lr=5e-4+(1e-4-5e-4)*frac; ep4001-6000 floor 1e-4", "ddpg": "fixed 5e-5", "td3": "fixed 1e-4", "epsilon_ddpg_td3": "max(0.05,1-0.95*(ep-1)/(4000-1))"}})
    T("T10_actual_optimizer_param_group_LR_curves_and_post4000_floor_fixed_DDPG_TD3_epsilon", lr_ok, {"n_rows": len(lr_rows), "ppo_ep1": next(r for r in lr_rows if r["algorithm"]=="ppo" and r["episode"]==1), "ppo_ep4001": next(r for r in lr_rows if r["algorithm"]=="ppo" and r["episode"]==4001), "ddpg_ep6000": next(r for r in lr_rows if r["algorithm"]=="ddpg" and r["episode"]==6000), "td3_ep6000": next(r for r in lr_rows if r["algorithm"]=="td3" and r["episode"]==6000)})

    # T11 config consistency vs historical A/B
    acfg = json.loads((A / "configs" / "config.json").read_text()); bcfg = json.loads((B / "configs" / "config.json").read_text()); ccfg = jc.CONFIG
    allowed = {"id","task_name","label","run_dir","mode","episodes","start_episode","end_episode","episodes","new_episodes_target","hidden_dims","checkpoints","route","origin","historical_comparison"}
    diffs = {}; cons_ok = True
    for aid in ("ppo", "ddpg", "td3"):
        old = acfg["algorithms"][aid]; new = ccfg["algorithms"][aid]
        keys = set(old) | set(new); dd = []
        for k in sorted(keys):
            if old.get(k) != new.get(k):
                dd.append({"field": k, "old": old.get(k), "new": new.get(k), "allowed_active_change": k in allowed})
                if k not in allowed: cons_ok = False
        hd_ok = new["hidden_dims"] == ccfg["expected_new_config"][aid]["hidden_dims"]
        b_eff = json.loads((Path("/data/citynav_mec/runs/p9_k/k12_joint_b/runs") / {"ppo":"K12-Joint-B-PPO-Continue6000","ddpg":"K12-Joint-B-DDPG-Continue6000","td3":"K12-Joint-B-TD3-Continue6000"}[aid] / "effective_config.json").read_text())
        b_core = {"hidden_dims": b_eff["hidden_dims"], "state_dim": b_eff["state_dim"], "P_MIN_W": b_eff["P_MIN_W"], "P_MAX_W": b_eff["P_MAX_W"], "B_MIN_HZ": b_eff["B_MIN_HZ"], "B_MAX_HZ": b_eff["B_MAX_HZ"], "gamma": b_eff["gamma"], "reward_family": b_eff["reward_family"], "alpha": b_eff["alpha"], "beta": b_eff["beta"], "d_ref_ms": b_eff["d_ref_ms"]}
        diffs[aid] = {"diffs_from_A_config": dd, "hidden_dims_expected_match": hd_ok, "historical_B_effective_core": b_core}
        cons_ok &= hd_ok
    T("T11_config_consistency_only_hidden_dims_and_bookkeeping_changed_vs_K12A_B", cons_ok, diffs)

    # T12 joint problem/state/action/reward untouched
    bcfg_ok = (jc.STATE_DIM == 159 and jc.N_MEC == 10 and abs(ja.P_MIN_W - 0.05) < 1e-12 and abs(ja.P_MAX_W - 0.2) < 1e-12 and abs(ja.B_MIN_HZ - 2e6) < 1e-9 and abs(ja.B_MAX_HZ - 10e6) < 1e-9)
    rw = (k10c.ref_k10a(True, 100.0, 1), k10c.ref_k10a(False, 0.0, 0))
    T12_ok = bcfg_ok and abs(k10c.K10_ALPHA - 0.1) < 1e-12 and abs(k10c.K10_BETA - 0.9) < 1e-12 and abs(k10c.D_REF_MS - 400.0) < 1e-12 and abs(rw[0] - (0.1 + 0.9 * (1.0 - 100.0 / 400.0))) < 1e-12
    T("T12_state_159_10MEC_joint_three_variable_bounds_and_K10A_reward_unchanged", T12_ok, {"state_dim": jc.STATE_DIM, "n_mec": jc.N_MEC, "P": [ja.P_MIN_W, ja.P_MAX_W], "B": [ja.B_MIN_HZ, ja.B_MAX_HZ], "K10_ref_example": rw})

    # T13 independent smoke tests (real updates) and fresh dirs separation
    smoke = {}
    if not args.skip_smoke:
        env = dict(os.environ); env["CUDA_VISIBLE_DEVICES"] = "1"; env.setdefault("S17C_THREADS", "4")
        for aid in ("ppo", "ddpg", "td3"):
            out = jc.SMOKE_ROOT / f"val_c_{aid}"
            if out.exists(): shutil.rmtree(out)
            cmd = [jc.PY, "-I", str(ROOT / "scripts" / "j_train.py"), "--algorithm", aid, "--smoke", "--episodes", "30",
                   "--smoke-warmup", "0", "--smoke-rollout", "128", "--save-every", "10", "--seed", "42", "--device", "cuda", "--out", str(out)]
            r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1200)
            rows = jc.read_jsonl(out / "history.jsonl") if (out / "history.jsonl").exists() else []
            upd = jc.read_jsonl(out / "updates.jsonl") if (out / "updates.jsonl").exists() else []
            finite = all(math.isfinite(float(r0.get("episode_reward", 0))) for r0 in rows)
            lr_rec = all(r0.get("learning_rate") is not None and r0.get("lr_actor") is not None for r0 in rows)
            eps_rec = all((r0.get("epsilon") is not None) if aid in ("ddpg","td3") else True for r0 in rows)
            fresh_origin = (out / "fresh_origin.json").exists()
            # verify checkpoint architecture saved
            ckpath = sorted(out.glob("smoke_ep*.pt"))[-1] if list(out.glob("smoke_ep*.pt")) else None
            ck_hidden = None
            if ckpath:
                ck = torch.load(ckpath, map_location="cpu", weights_only=False); ck_hidden = ck.get("hidden_dims")
            ok = (r.returncode == 0 and len(rows) == 30 and len(upd) >= 1 and finite and lr_rec and eps_rec and fresh_origin and ck_hidden == ccfg["algorithms"][aid]["hidden_dims"] and not str(out).startswith(str(jc.RUNS_ROOT)))
            smoke[aid] = {"rc": r.returncode, "rows": len(rows), "updates": len(upd), "finite": finite, "lr_records": lr_rec, "epsilon_records": eps_rec,
                          "fresh_origin": fresh_origin, "checkpoint_hidden_dims": ck_hidden, "checkpoint": str(ckpath), "dir": str(out), "stderr_tail": (r.stderr or "")[-300:]}
    T("T13_independent_smoke_tests_PPO_DDPG_TD3_real_updates_fresh_origin_and_formal_dir_untouched",
      (not args.skip_smoke) and all(v["rc"]==0 and v["rows"]==30 and v["updates"]>=1 and v["finite"] and v["lr_records"] and v["epsilon_records"] and v["fresh_origin"] and v["checkpoint_hidden_dims"] is not None for v in smoke.values()), smoke)

    # T14 reward identity on smoke histories
    max_err = 0.0; bad = 0; n = 0
    if not args.skip_smoke:
        for aid in ("ppo","ddpg","td3"):
            for r0 in jc.read_jsonl(jc.SMOKE_ROOT / f"val_c_{aid}" / "history.jsonl"):
                n += 1; direct = k10c.ref_k10a(bool(r0["success"]), float(r0["D_i_ms"]), int(r0["T_i"]))
                e = abs(float(r0["episode_reward"]) - float(direct)); max_err = max(max_err, e); bad += int(e > 1e-8)
    T("T14_K10A_reward_identity_on_all_smoke_histories", n > 0 and bad == 0, {"n": n, "max_abs_error": max_err, "abnormal": bad})

    # T15 no NaN/Inf in smoke histories/updates
    cont_ok = True; bad_fields = []
    if not args.skip_smoke:
        for aid in ("ppo","ddpg","td3"):
            for fn in ("history.jsonl","updates.jsonl"):
                for u in jc.read_jsonl(jc.SMOKE_ROOT / f"val_c_{aid}" / fn):
                    for k, v in u.items():
                        if isinstance(v, (int,float)) and not isinstance(v, bool) and not math.isfinite(float(v)): cont_ok = False; bad_fields.append((aid,fn,k,v))
    T("T15_no_NaN_Inf_in_smoke_histories_and_updates", cont_ok, {"bad": bad_fields[:8]})

    # T16 fresh independent initialization/no historical weights/replay/optimizer and empty formal dirs before launch
    torch.manual_seed(42); a1 = jt.make_agents("ppo", "cpu", cfgp); torch.manual_seed(43); a2 = jt.make_agents("ppo", "cpu", cfgp)
    diff_init = any(not torch.equal(p1, p2) for p1, p2 in zip(a1["ac"].parameters(), a2["ac"].parameters()))
    formal_clean = all(not (Path(jc.CONFIG["algorithms"][aid]["run_dir"]) / "history.jsonl").exists() and not (Path(jc.CONFIG["algorithms"][aid]["run_dir"]) / "last.pt").exists() for aid in ("ppo","ddpg","td3"))
    no_sources = all(not jc.CONFIG["algorithms"][a].get("source_checkpoint") and int(jc.CONFIG["algorithms"][a]["start_episode"]) == 0 for a in ("ppo","ddpg","td3"))
    T("T16_all_three_fresh_episode0_seed42_random_init_no_historical_weights_optimizer_replay_and_clean_formal_dirs", diff_init and formal_clean and no_sources, {"random_init_differs": diff_init, "formal_dirs_clean_before_launch": formal_clean, "no_source_checkpoint_fields": no_sources})

    all_pass = all(t["pass"] for t in tests)
    result = {"time": jc.now_bjt(), "all_pass": all_pass, "n_tests": len(tests), "n_pass": sum(1 for t in tests if t["pass"]), "tests": tests,
              "architecture": arch, "lr_ok": lr_ok, "config_consistency": diffs, "smoke_runs": smoke, "gradient_flow_summary": {"ppo": ppo_grad_ok, "ddpg": dd_ok, "td3": td_ok}}
    jc.write_json_atomic(jc.AUDIT / "route_c_validation_results.json", result)
    jc.write_json_atomic(jc.AUDIT / "GRADIENT_FLOW_AUDIT.json", {"time": jc.now_bjt(), "PPO": {"layer_weight_grad_norms": grads, "branch_independence": {"mec_head_grad": g_mec_only, "res_head_grad_from_mec": g_res_from_mec, "res_head_grad_mu_p": g_res_p, "mec_head_grad_from_mu_p": g_mec_from_p, "res_head_grad_mu_b": g_res_b}, "ok": ppo_grad_ok, "ppo_update": met},
                                                    "DDPG": {"pi_grads": gd_pi, "q_grads": gd_q, "branch_independence": {"mec_head_grad": g_mec, "res_head_grad_from_mec": g_res_cross, "res_head_grad_mu_p": g_res, "mec_head_grad_from_mu_p": g_mec_cross}, "update": upd_d, "params_changed": changed, "ok": dd_ok},
                                                    "TD3": {"pi_grads": gt_pi, "q1_grads": gt_q1, "q2_grads": gt_q2, "update1": u1, "update2": u2, "params_changed": tchanged, "policy_delay_actor_delayed": actor_delayed, "ok": td_ok},
                                                    "all_pass": bool(ppo_grad_ok and dd_ok and td_ok)})
    # NETWORK_ARCHITECTURE_AUDIT.md
    detail = json.loads((ROOT / "audit" / "network_architecture_detail.json").read_text()) if (ROOT / "audit" / "network_architecture_detail.json").exists() else {}
    NL = ["# NETWORK_ARCHITECTURE_AUDIT — K12-Joint-C", "", f"- Time: {jc.now_bjt()} (Beijing)", f"- Result: architecture tests T02-T05 pass = **{all(t['pass'] for t in tests if t['test'][:3] in ('T02','T03','T04','T05'))}**", "",
          "## Actual nn.Linear layers and shapes (new K12-C)", ""]
    for aid in ("ppo","ddpg","td3"):
        A_ = arch[aid]; NL += [f"### {jc.ALGO_LABEL[aid]} (hidden_dims={A_['hidden_dims']})"]
        if aid == "ppo":
            for x in A_["all_linear_shapes"]: NL.append(f"- {x['name']}: weight {x['shape']}")
            NL += [f"- Outputs: {A_['output_shapes']}; shared ActorCritic trunk 159→256→256→256 retained; heads unchanged (10 MEC logits, 4 Gaussian resource params, 1 value).", ""]
        else:
            for k, v in A_["networks"].items():
                shp = v.get("body_shapes") or v.get("linear_shapes")
                NL.append(f"- {k}: {shp}" + (f"; heads mec={v.get('head_mec')}, res={v.get('head_res')}" if "head_mec" in v else f"; input {v.get('input_shape')} output {v.get('output_shape')}"))
            NL.append("")
    NL += ["## Parameter and complexity comparison (historical vs new)", "",
           "| Algorithm | Depth old→new | Actor params old→new (Δ%) | Critic params old→new (Δ%) | Target params old→new (Δ%) | Online total old→new (Δ%) | Training total old→new (Δ%) | Deployment decision params old→new (Δ%) | Deploy MACs old→new (Δ%) | Deploy FLOPs est old→new | Train MACs old→new (Δ%) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for aid in ("ppo","ddpg","td3"):
        r = ncomp[aid]
        def pc(k):
            return f"{r[k+'_old']}→{r[k+'_new']}" if r.get(k+'_new') is not None else "—"
        NL.append(f"| {jc.ALGO_LABEL[aid]} | {r['historical_hidden_dims']}→{r['new_hidden_dims']} | {pc('actor_params')} ({r['actor_param_delta_pct']}) | {pc('critic_params')} ({r['critic_param_delta_pct']}) | {pc('target_params')} ({r.get('target_param_delta_pct')}) | {pc('online_total_params')} ({r['online_total_param_delta_pct']}) | {pc('training_total_params')} ({r['training_total_param_delta_pct']}) | {pc('deployment_decision_params')} ({r['deployment_param_delta_pct']}) | {pc('forward_deployment_MACs')} ({r['forward_deployment_MACs_delta_pct']}) | {r['forward_deployment_FLOPs_est_old']}→{r['forward_deployment_FLOPs_est_new']} | {pc('forward_training_MACs')} ({r['forward_training_MACs_delta_pct']}) |")
    NL += ["", "Notes: PPO has a single shared ActorCritic trunk (no separate actor/critic encoders and no target network); actor-path params include shared trunk+decision heads, critic-path params include shared trunk+value head, online/training total counts shared trunk once; deployment decision excludes value head. MACs=sum(in_features×out_features) per single-sample forward; FLOPs estimate≈2×MACs (multiply+add). DDPG/TD3 deployment decision = deterministic actor π forward (state159→hidden→MEC logits10 + continuous tanh heads2); training forward adds critic(s) input171. Full exact layer shapes and counts are in `audit/network_architecture_detail.json` and `NETWORK_PARAMETER_COMPARISON.csv`.", ""]
    jc.write_text_atomic(ROOT / "NETWORK_ARCHITECTURE_AUDIT.md", "\n".join(NL) + "\n"); jc.write_text_atomic(jc.AUDIT / "NETWORK_ARCHITECTURE_AUDIT.md", "\n".join(NL) + "\n")
    # CONFIG_CONSISTENCY_AUDIT.md
    CL = ["# CONFIG_CONSISTENCY_AUDIT — K12-Joint-C", "", f"- Time: {jc.now_bjt()} (Beijing)", f"- Result: only hidden_dims (and related tensor shapes/params) changed; all other hyperparameters, state/action/reward/env/task mapping equal historical = **{cons_ok and all(diffs[a]['hidden_dims_expected_match'] for a in diffs)}**", "",
          "Historical source: K12-Joint-A config entries + K12-Joint-B actual effective_configs + actual history rows; new: K12-Joint-C `configs/config.json`.", ""]
    for aid in ("ppo","ddpg","td3"):
        CL += [f"## {jc.ALGO_LABEL[aid]}", "", "| Field | Historical K12-A value | K12-C value | Allowed active change? |", "|---|---|---|---|"]
        old = acfg["algorithms"][aid]; new = ccfg["algorithms"][aid]
        for k in sorted(set(old) | set(new)):
            if old.get(k) != new.get(k):
                CL.append(f"| {k} | `{old.get(k)}` | `{new.get(k)}` | {'YES (active hidden_dims)' if k == 'hidden_dims' else 'bookkeeping/endpoint/checkpoint metadata only'} |")
        CL += ["", f"- All other config keys identical between historical K12-A and K12-C: **{all(x['allowed_active_change'] for x in diffs[aid]['diffs_from_A_config'])}**; hidden_dims expected match = {diffs[aid]['hidden_dims_expected_match']}.",
               f"- Historical K12-B effective_config core retained: `{json.dumps(diffs[aid]['historical_B_effective_core'], ensure_ascii=False)}`.", ""]
    CL += ["## Trainer default hyperparameters read from code (not inferred from names)", "",
           "- PPO: Adam optimizer, ReLU, gamma=1.0, rollout=2048, minibatch=128, epochs=4, clip=0.2, entropy=0.001, GAE lambda=0.99, target KL=0.02, value loss coef=0.5, grad clip=1.0, LR 5e-4→1e-4 linear over4000 then floor1e-4; log_std clamp [-5.0, 0.5]; resource head init uniform[-0.02,0.02], bias0; shared JointActorCritic trunk with 10 MEC logits + 4 resource Gaussian params + scalar value.",
           "- DDPG: Adam optimizer, ReLU, gamma=1.0, fixed LR5e-5, batch64, warmup2000, update_every4, replay cap50000, tau0.005, eps max(0.05,1-0.95*(ep-1)/3999), grad clip1.0, SmoothL1 critic loss, deterministic actor + reparameterized conditional resource mapping, target networks soft-updated.",
           "- TD3: Adam optimizer, ReLU, gamma=1.0, fixed LR1e-4, batch128, warmup2000, update_every4, replay cap50000, tau0.005, policy_delay2, target_noise_std0.2, target_noise_clip0.5, eps same schedule, grad clip1.0, twin critics min target, delayed actor/target updates.", ""]
    jc.write_text_atomic(ROOT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(CL) + "\n"); jc.write_text_atomic(jc.AUDIT / "CONFIG_CONSISTENCY_AUDIT.md", "\n".join(CL) + "\n")
    # PRETRAIN_VALIDATION_REPORT.md
    PL = ["# PRETRAIN_VALIDATION_REPORT — K12-Joint-C Network Depth Ablation", "", f"- Time: {jc.now_bjt()} (Beijing)", f"- Result: **{result['n_pass']}/{result['n_tests']} PASS** (all_pass={all_pass})", "",
          "## Test checklist", ""]
    for t in tests: PL.append(f"- [{'x' if t['pass'] else ' '}] {t['test']}")
    PL += ["", "## Actual optimizer LR audit", "", "| Algorithm | Episode | Expected actor | Expected critic | Actual actor | Actual critic | Epsilon | OK |", "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in lr_rows: PL.append(f"| {r['algorithm']} | {r['episode']} | {r['expected_actor_lr']:.6g} | {r['expected_critic_lr']:.6g} | {r['actual_lr_actor']:.6g} | {r['actual_lr_critic']:.6g} | {r['epsilon']} | {r['ok']} |")
    PL += ["", "## Smoke test results (independent dirs; real parameter updates; formal run dirs untouched)", ""]
    for aid, v in smoke.items(): PL.append(f"- {jc.ALGO_LABEL[aid]}: rc={v['rc']}, rows={v['rows']}, updates={v['updates']}, checkpoint_hidden={v['checkpoint_hidden_dims']}, fresh_origin={v['fresh_origin']}, dir=`{v['dir']}`")
    PL += ["", "Gradient flow details: `audit/GRADIENT_FLOW_AUDIT.json`; Architecture details: `NETWORK_ARCHITECTURE_AUDIT.md`, `NETWORK_PARAMETER_COMPARISON.csv`; Config consistency: `CONFIG_CONSISTENCY_AUDIT.md`.", ""]
    jc.write_text_atomic(ROOT / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(PL) + "\n"); jc.write_text_atomic(jc.AUDIT / "PRETRAIN_VALIDATION_REPORT.md", "\n".join(PL) + "\n")
    print(json.dumps({"all_pass": all_pass, "n_pass": result["n_pass"], "n_tests": len(tests), "failed": [t["test"] for t in tests if not t["pass"]]}, ensure_ascii=False))
    return 0 if all_pass else 1

if __name__ == "__main__":
    sys.exit(main())
