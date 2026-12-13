#!/usr/bin/env python3
"""K4-A: evaluate J1A_M / J1BC_M on K2-visited states (diagnostic only).

Reads Dataset-K (K2 closed-loop states on 300 independent dev tasks), rebuilds
the 4786-d Feature-M input with the P9-J normalisation, and reports action,
agreement, disagreement, calibration and Stop/turn metrics per DRL algorithm.
Nothing here is used to train or select any predictor.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P9K = HERE.parents[1]
STAGE17D = P9K.parent
P9J = STAGE17D / "p9_j"
sys.path.insert(0, str(P9K / "scripts"))
sys.path.insert(0, str(P9J / "scripts"))

import k_common as kc                                # noqa: E402
import j1_data as jd                                 # noqa: E402
from train_predictor import ActionNet, AgreeNet      # noqa: E402

RUNS = Path("/data/citynav_mec/runs/p9_k/k4/dataset_k")
OUT = HERE
ALGOS = ("dqn", "sac", "ppo", "td3", "ddpg")
ACTIONS = ("Stop", "Fwd", "TurnLeft", "TurnRight")
AGREE = ("small", "medium", "tm", "large")
M_FIELDS = [("state129", "state129"), ("cur_pool", "cur_pool"),
            ("target", "target"), ("hist_vis", "hist_vis"),
            ("belief", "belief"), ("match", "match"),
            ("landmarks", "landmarks"), ("uav", "uav"),
            ("hist_pose", "hist_pose"), ("hist_act", "hist_act")]


def load_model(name, device):
    d = (P9J / "j1_predictors/action_prediction/J1A_M" if name == "J1A_M"
         else P9J / "j1_predictors/disagreement_detection/J1BC_M")
    cfg = json.loads((d / "config.json").read_text())
    m = (ActionNet(cfg["d_in"], cfg["hidden"]) if name == "J1A_M"
         else AgreeNet(cfg["d_in"], cfg["hidden"], cfg.get("disagree_head",
                                                           False)))
    ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
    m.load_state_dict(ck["model"])
    m.to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def featurize(feats):
    parts = []
    for save, key in M_FIELDS:
        st = kc.NORM[key]
        mean = np.asarray(st["mean"], np.float32)
        std = np.asarray(st["std"], np.float32)
        x = np.asarray(feats[save], np.float32)
        parts.append((x - mean) / np.maximum(std, 1e-6))
    return np.concatenate(parts, axis=1)


def load_algo(algo):
    fs = sorted(glob.glob(str(RUNS / algo / "shard0/task_*.npz")))
    feats = {k: [] for k, _ in M_FIELDS}
    y_act, y_agree, y_dis = [], [], []
    n = 0
    for p in fs:
        z = np.load(p, allow_pickle=False)
        for save, _ in M_FIELDS:
            feats[save].append(z[save])
        y_act.append(z["actions"])            # (T,5)
        y_agree.append(z["agree"])            # (T,4)
        y_dis.append(z["disagree"])           # (T,)
        n += z["actions"].shape[0]
    for k in feats:
        feats[k] = np.concatenate(feats[k], 0)
    return (featurize(feats), np.concatenate(y_act, 0),
            np.concatenate(y_agree, 0), np.concatenate(y_dis, 0), n)


def action_metrics(prob, y):
    pred = prob.argmax(-1)
    cm = np.zeros((4, 4), np.int64)
    for h in range(5):
        np.add.at(cm, (y[:, h], pred[:, h]), 1)
    per = {}
    f1s = []
    for c, name in enumerate(ACTIONS):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        per[name] = {"precision": float(prec), "recall": float(rec),
                     "f1": float(f1)}
        f1s.append(f1)
    heads = []
    for h in range(5):
        p = prob[:, h, :].argmax(-1)
        acc = float(np.mean(p == y[:, h]))
        f1, _ = jd.macro_f1_multiclass(y[:, h], p, 4)
        conf = prob[:, h, :].max(-1)
        hce = float(np.mean((p != y[:, h]) & (conf >= 0.9)))
        heads.append({"acc": acc, "macro_f1": f1, "high_conf_err": hce})
    conf = prob.max(-1)
    top = prob.argmax(-1)
    correct = (top == y)
    ece = float(jd.ece(correct.ravel(), conf.ravel()))
    return {
        "heads": heads,
        "mean_acc": float(np.mean([h["acc"] for h in heads])),
        "mean_macro_f1": float(np.mean([h["macro_f1"] for h in heads])),
        "all5_correct": float(np.mean(np.all(top == y, axis=1))),
        "per_action": per,
        "macro_f1_4class": float(np.mean(f1s)),
        "stop_f1": per["Stop"]["f1"],
        "turn_f1": float(np.mean([per["TurnLeft"]["f1"],
                                  per["TurnRight"]["f1"]])),
        "high_conf_err": float(np.mean((top != y) & (conf >= 0.9))),
        "ece": ece,
        "confusion": cm.tolist(),
    }


def agreement_metrics(prob, y):
    heads = []
    for k in range(4):
        m = jd.binary_metrics(y[:, k], prob[:, k], 0.5)
        m["macro_f1"] = jd.macro_f1_binary(y[:, k], prob[:, k], 0.5)
        m["auroc"] = jd.auroc(y[:, k], prob[:, k])
        m["auprc"] = jd.auprc(y[:, k], prob[:, k])
        m["ece"] = jd.ece(y[:, k], prob[:, k])
        heads.append(m)
    return {"heads": heads,
            "mean_macro_f1": float(np.mean([h["macro_f1"] for h in heads])),
            "mean_acc": float(np.mean([h["acc"] for h in heads]))}


def disagreement_metrics(prob, y):
    m = jd.binary_metrics(y, prob, 0.5)
    m["macro_f1"] = jd.macro_f1_binary(y, prob, 0.5)
    m["auroc"] = jd.auroc(y, prob)
    m["auprc"] = jd.auprc(y, prob)
    m["ece"] = jd.ece(y, prob)
    m["high_conf_err"] = float(np.mean((prob >= 0.9) & (y == 0)))
    return m


def main():
    device = sys.argv[1] if len(sys.argv) > 1 else "cuda:1"
    ma = load_model("J1A_M", device)
    mb = load_model("J1BC_M", device)
    ref = {}
    for name, d in (("J1A_M", P9J / "j1_predictors/action_prediction/J1A_M"),
                    ("J1BC_M", P9J / "j1_predictors/disagreement_detection/"
                                     "J1BC_M")):
        p = d / "test_metrics.json"
        if p.exists():
            ref[name] = json.loads(p.read_text())
    result = {"reference_p9j": ref, "algorithms": {}}
    for algo in ALGOS:
        X, ya, yg, yd, n = load_algo(algo)
        with torch.no_grad():
            probs = []
            ags = []
            diss = []
            for lo in range(0, n, 8192):
                xb = torch.as_tensor(X[lo:lo + 8192], device=device)
                probs.append(torch.softmax(ma(xb), -1).cpu().numpy())
                o, d = mb(xb)
                ags.append(torch.sigmoid(o).cpu().numpy())
                diss.append(torch.sigmoid(d).cpu().numpy())
        pa = np.concatenate(probs, 0)
        pg = np.concatenate(ags, 0)
        pd = np.concatenate(diss, 0)
        result["algorithms"][algo] = {
            "n_states": int(n),
            "action": action_metrics(pa, ya),
            "agreement": agreement_metrics(pg, yg),
            "disagreement": disagreement_metrics(pd, yd),
            "label_rates": {"disagree": float(np.mean(yd)),
                            "stop": float(np.mean(ya == 3)),
                            "turn": float(np.mean((ya == 1) | (ya == 2)))},
        }
        print(algo, "n", n, "action_f1",
              round(result["algorithms"][algo]["action"]["mean_macro_f1"], 4),
              "agree_f1", round(result["algorithms"][algo]["agreement"][
                  "mean_macro_f1"], 4),
              "dis_f1", round(result["algorithms"][algo]["disagreement"][
                  "macro_f1"], 4), flush=True)
    (OUT / "k4a_diagnostics.json").write_text(json.dumps(result, indent=1))
    print("wrote", OUT / "k4a_diagnostics.json")


if __name__ == "__main__":
    main()
