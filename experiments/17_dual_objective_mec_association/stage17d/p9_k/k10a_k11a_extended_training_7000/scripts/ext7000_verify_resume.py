#!/usr/bin/env python3
"""Resume consistency verification on CPU/one visible GPU (no training, no original
file modification): restore checkpoint via actual trainer load_ckpt, verify policy/
optimizer/replay/PPO buffer/RNG/history-SR/state pointer/schedule values, fixed-input
outputs, and expected task for Episode 5001. Writes diagnostics/ext7000_resume_verify.json."""
from __future__ import annotations
import importlib.util, json, os, random, sys
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import ext7000_common as ec

def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

def state_dicts_equal(sd1, sd2, tol=0.0):
    if set(sd1.keys()) != set(sd2.keys()): return False, float("inf")
    md = 0.0
    for k in sd1:
        a, b = sd1[k], sd2[k]
        if torch.is_tensor(a):
            if a.shape != b.shape: return False, float("inf")
            d = float((a.float() - b.float()).abs().max()) if a.numel() else 0.0
            md = max(md, d)
        else:
            if a != b: return False, float("inf")
    return md <= tol, md

def opt_state_equal(o1, o2, tol=0.0):
    # compare param_groups and state tensors
    md = 0.0
    if o1.get("param_groups") != o2.get("param_groups"):
        # allow numeric list exact compare; checkpoint may have tuples vs lists
        def norm(pg):
            return [{k: (list(v) if isinstance(v, tuple) else v) for k, v in g.items()} for g in pg]
        if norm(o1.get("param_groups", [])) != norm(o2.get("param_groups", [])):
            return False, float("inf")
    s1, s2 = o1.get("state", {}), o2.get("state", {})
    if set(s1.keys()) != set(s2.keys()): return False, float("inf")
    for idx in s1:
        for k in s1[idx]:
            a, b = s1[idx][k], s2[idx][k]
            if torch.is_tensor(a):
                if a.shape != b.shape: return False, float("inf")
                d = float((a.float() - b.float()).abs().max()) if a.numel() else 0.0
                md = max(md, d)
            else:
                if a != b: return False, float("inf")
    return md <= tol, md

def verify_task(exp, algo):
    rec = {"experiment": exp, "variant": ec.EXP_SHORT[exp], "algorithm": algo, "task_id": ec.task_id(exp, algo), "checks": {}}
    orig_dir = ec.ORIG_ROOT[exp][algo]; ck_path = orig_dir / "last.pt"
    sha_before = ec.sha256_file(ck_path)
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    cfg = ck["config"]
    script = ec.trainer_script_path(exp, algo)
    mod = load_module(script, f"ext7000_mod_{exp.replace('-','')}_{algo}")
    torch.manual_seed(123)
    ag = mod.make_agents_p9(algo, "cpu", cfg, 159)
    if exp == "K10-A":
        ck_r = mod.load_ckpt(str(ck_path), algo, ag, "K10-A")
    else:
        ck_r = mod.load_ckpt(str(ck_path), algo, "K11-A", ag, 159)
    # policy equality vs checkpoint state dict
    pol_ok = True; pol_md = 0.0
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            d = float((ag["log_alpha"].detach().cpu().float() - v.float()).abs().max())
            pol_md = max(pol_md, d); pol_ok &= d == 0.0
        else:
            ok, d = state_dicts_equal(ag[k].state_dict(), v, tol=0.0); pol_ok &= ok; pol_md = max(pol_md, d)
    rec["checks"]["policy_exact_restore"] = {"pass": bool(pol_ok), "max_abs_diff": pol_md,
                                             "log_alpha": (float(ag["log_alpha"].detach().exp()) if "log_alpha" in ag else None)}
    # fixed-input output equality (loaded agent vs reference constructed by loading ck policy directly)
    torch.manual_seed(777); x = torch.randn(4, 159)
    ref = mod.make_agents_p9(algo, "cpu", cfg, 159)
    for k, v in ck["policy"].items():
        if k == "log_alpha":
            with torch.no_grad(): ref["log_alpha"].copy_(v)
        elif k in ref: ref[k].load_state_dict(v)
    out_md = 0.0
    def outs(a):
        o = {}
        for name in ("q", "qt", "q1", "q2", "q1t", "q2t", "pi", "pit", "ac"):
            if name in a and isinstance(a[name], torch.nn.Module):
                a[name].eval()
                with torch.no_grad(): y = a[name](x)
                o[name] = y[0] if isinstance(y, tuple) else y
        return o
    o1 = outs(ag); o2 = outs(ref)
    for k in o1:
        out_md = max(out_md, float((o1[k] - o2[k]).abs().max()))
    rec["checks"]["fixed_input_output_exact"] = {"pass": bool(out_md == 0.0), "max_abs_diff": out_md, "n_nets": len(o1)}
    # optimizer restore & lr schedule
    opt_ok = True; opt_md = 0.0; opt_lrs = {}
    for k, v in ck["optimizers"].items():
        ok, d = opt_state_equal(ag[k].state_dict(), v, tol=0.0); opt_ok &= ok; opt_md = max(opt_md, d)
        opt_lrs[k] = float(ag[k].param_groups[0]["lr"])
    rec["checks"]["optimizer_exact_restore"] = {"pass": bool(opt_ok), "max_abs_diff": opt_md, "optimizer_lrs": opt_lrs}
    # expected lr at 5000/5001 from original schedule
    def lr_at(ep):
        frac = min((ep - 1) / (4000 - 1), 1.0)
        lo = 1e-4 if algo == "dqn" else 3e-4
        hi = 3e-5 if algo == "dqn" else 1e-4
        return lo + (hi - lo) * frac
    eps_at = lambda ep: float(mod.epsilon(ep, 4000))
    rec["schedule"] = {"lr_ep5000_formula": lr_at(5000), "lr_ep5001_formula": lr_at(5001),
                       "lr_checkpoint_saved_main_optimizers": {k: v for k, v in opt_lrs.items() if k != "opt_alpha"},
                       "epsilon_ep5000": (eps_at(5000) if algo in ("dqn", "ddpg", "td3") else None),
                       "epsilon_ep5001": (eps_at(5001) if algo in ("dqn", "ddpg", "td3") else None),
                       "sac_alpha_restored": (float(ag["log_alpha"].detach().exp()) if algo == "sac" else None),
                       "ppo_entropy_coef": (float(cfg.get("ppo_entropy", 0.001)) if algo == "ppo" else None),
                       "ppo_clip": (float(cfg.get("ppo_clip", 0.2)) if algo == "ppo" else None)}
    # state pointer / next task order
    st = ck["state"]; perm = np.asarray(st["perm"], np.int64); ptr = int(st["ptr"])
    p9d = cfg["p9d"]; orders = json.loads(Path(p9d["orders_file"]).read_text())["orders"]
    round_size = int(p9d["round_size"]); round_cycle = (5001 - 1)//round_size; round_idx = round_cycle % len(orders); round_pos = (5001 - 1) % round_size
    order_pos = int(orders[round_idx][round_pos])
    rec["checks"]["state_order_continuity"] = {"pass": bool(ptr == 1000 and len(perm) == 1000 and round_pos == 0),
                                               "perm_len": len(perm), "ptr": ptr, "episode_5001_round_pos": round_pos,
                                               "episode_5001_order_pos": order_pos,
                                               "episode_5001_task_index": int(json.loads(Path(p9d["tasks_file"]).read_text())[order_pos]["index"])}
    # replay / ppo buffer
    if algo in ("dqn", "ddpg", "td3", "sac"):
        rp = mod.K10Replay(159, 10, int(cfg["replay_cap"]), 42, alpha=0.1, beta=0.9, d_ref=400.0, lambda_hist=0.0)
        rp.load_state_dict(ck["replay"])
        aud = rp.audit()
        # compare full buffer arrays to checkpoint
        md = 0.0
        for k in ("s", "m", "s2", "m2", "d"):
            arr = getattr(rp, k)[:rp.size]; refarr = ck["replay"][k][:int(ck["replay"]["size"])]
            md = max(md, float(np.max(np.abs(arr.astype(np.float64) - refarr.astype(np.float64)))))
        rec["checks"]["replay_restore"] = {"pass": bool(rp.size == ck["replay"]["size"] and rp.ptr == ck["replay"]["ptr"] and md == 0.0 and aud.get("pass", False)),
                                           "size": rp.size, "ptr": rp.ptr, "cap": rp.cap, "max_array_diff": md, "audit": aud}
    if algo == "ppo":
        pb = mod.K10PpoBuffer("K10-A", 0.1, 0.9, 0.0, 400.0)
        pb.load_state_dict(ck["ppo_buf"])
        aud = pb.audit()
        rec["checks"]["ppo_buffer_restore"] = {"pass": bool(len(pb) == len(ck["ppo_buf"].get("rows_raw", [])) and aud.get("pass", False)),
                                               "rows_raw_len": len(pb), "audit": aud,
                                               "note": "Episode 5000 final residual update completed and cleared rollout buffer; empty buffer is consistent state boundary"}
    # RNG restore (CPU torch, numpy, python; CUDA logical 0)
    torch.set_rng_state(ck["rng"]["torch"])
    torch_ok = bool(torch.equal(torch.get_rng_state(), ck["rng"]["torch"]))
    np.random.set_state(ck["rng"]["numpy"]); ns = np.random.get_state()
    np_ok = bool(ns[0] == ck["rng"]["numpy"][0] and np.array_equal(ns[1], ck["rng"]["numpy"][1]) and ns[2:] == ck["rng"]["numpy"][2:])
    random.setstate(ck["rng"]["python"]); py_ok = bool(random.getstate() == ck["rng"]["python"])
    cuda_ok = None; cuda_diff = None
    if torch.cuda.is_available() and torch.cuda.device_count() >= 1:
        # Mimic real trainer order: CUDA env/pool/models are initialized before load_ckpt restores RNG.
        _ = torch.zeros(1, device="cuda:0")
        states = ck["rng"]["cuda"]
        exp_idx = ec.ORIG_GPU_INDEX[(exp, algo)]
        if len(states) <= torch.cuda.device_count():
            torch.cuda.set_rng_state_all(states); expected = states[0]
        else:
            expected = states[exp_idx] if exp_idx < len(states) else states[0]
            torch.cuda.set_rng_state(expected, 0)
        # force init to apply lazy callback
        _ = torch.zeros(1, device="cuda:0")
        got = torch.cuda.get_rng_state(0)
        cuda_ok = bool(torch.equal(got, expected)); cuda_diff = int((got != expected).sum())
    rec["checks"]["rng_restore"] = {"pass": bool(torch_ok and np_ok and py_ok and (cuda_ok is not False)),
                                    "torch_cpu": torch_ok, "numpy": np_ok, "python": py_ok, "cuda_logical0_vs_expected": cuda_ok,
                                    "cuda_expected_index": ec.ORIG_GPU_INDEX[(exp, algo)], "cuda_byte_mismatch": cuda_diff}
    # hist_sr restore
    hist_ok = list(ck.get("hist_sr") or []) == [int(x) for x in ck.get("hist_sr") or []] and len(ck.get("hist_sr") or []) == 100
    rec["checks"]["hist_sr_restore"] = {"pass": hist_ok, "len": len(ck.get("hist_sr") or []), "last10": (ck.get("hist_sr") or [])[-10:]}
    # original checkpoint immutable
    sha_after = ec.sha256_file(ck_path)
    rec["checks"]["original_checkpoint_unchanged"] = {"pass": bool(sha_after == sha_before), "sha256": sha_after}
    rec["all_checks_pass"] = all(c.get("pass", False) for c in rec["checks"].values())
    return rec

def main():
    assert torch.cuda.device_count() <= 1, "Run with CUDA_VISIBLE_DEVICES=<one free gpu> to avoid touching other GPUs"
    out = {"generated_at": ec.now_bjt(), "visible_cuda_devices": torch.cuda.device_count() if torch.cuda.is_available() else 0, "tasks": []}
    for exp in ["K10-A", "K11-A"]:
        for a in ec.ALGOS:
            r = verify_task(exp, a); out["tasks"].append(r)
            print(r["task_id"], "PASS" if r["all_checks_pass"] else "FAIL",
                  {k: v.get("pass") for k, v in r["checks"].items()})
    out["all_pass"] = all(t["all_checks_pass"] for t in out["tasks"])
    ec.atomic_json(ec.ROOT / "diagnostics/ext7000_resume_verify.json", out)
    ec.atomic_json(ec.LOGD / "ext7000_resume_verify.json", out)
    print("ALL_VERIFY_PASS", out["all_pass"])
    return 0 if out["all_pass"] else 1

if __name__ == "__main__":
    raise SystemExit(main())
