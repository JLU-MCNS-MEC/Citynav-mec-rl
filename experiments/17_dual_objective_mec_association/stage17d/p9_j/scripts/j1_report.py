#!/usr/bin/env python3
"""P9-J1 comparison report and figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

P9J = Path(__file__).resolve().parents[1]
BASE = P9J / "j1_predictors"
OUT = BASE / "comparison"
PLOTS = P9J / "plots"
MODELS = [
    ("J1A_S", "action", "S", "action_prediction/J1A_S"),
    ("J1A_M", "action", "M", "action_prediction/J1A_M"),
    ("J1B_S", "agreement", "S", "agreement_prediction/J1B_S"),
    ("J1B_M", "agreement", "M", "agreement_prediction/J1B_M"),
    ("J1BC_S", "agreement+dis", "S", "disagreement_detection/J1BC_S"),
    ("J1BC_M", "agreement+dis", "M", "disagreement_detection/J1BC_M"),
]


def load(name, task, mode, rel):
    d = BASE / rel
    try:
        cfg = json.loads((d / "config.json").read_text())
        tm = json.loads((d / "test_metrics.json").read_text())
        hist = [json.loads(x) for x in (d / "history.jsonl").read_text().splitlines()]
    except Exception:
        return None
    action_f1 = None
    if task == "action":
        ag = tm["derived_agreement"]
        # headline metric = agreement derived from the five action heads
        f1 = ag["mean_macro_f1"]
        acc = ag["mean_acc"]
        action_f1 = tm["action"]["mean_macro_f1"]
        dis = None
    else:
        ag = tm["agreement"]
        f1 = ag["mean_macro_f1"]
        acc = ag["mean_acc"]
        dis = tm.get("disagreement")
    so = tm["swap_opportunity"]
    row = {
        "model": name, "task": task, "mode": mode,
        "params": tm["params"], "d_in": cfg["d_in"],
        "best_epoch": tm["best_epoch"], "best_val": tm["best_val_metric"],
        "agreement_macro_f1": f1, "agreement_acc": acc,
        "action_macro_f1": action_f1,
        "agreement_auroc": ag.get("mean_auroc"),
        "disagreement_f1": dis["f1"] if dis else None,
        "disagreement_recall": dis["recall"] if dis else None,
        "disagreement_auprc": dis.get("auprc") if dis else None,
        "error_swap_tau095": so.get("0.95", {}).get("error_swap_rate"),
        "capture_tau095": so.get("0.95", {}).get("capture_ratio"),
        "coverage_tau095": so.get("0.95", {}).get("opportunity_coverage"),
        "error_swap_tau09": so.get("0.9", {}).get("error_swap_rate"),
        "capture_tau09": so.get("0.9", {}).get("capture_ratio"),
        "coverage_tau09": so.get("0.9", {}).get("opportunity_coverage"),
        "swap_opportunity": so,
    }
    return row, hist, tm


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    rows = []
    hist = {}
    details = {}
    for name, task, mode, rel in MODELS:
        r = load(name, task, mode, rel)
        if r is None:
            print("missing", name)
            continue
        row, h, tm = r
        rows.append(row); hist[name] = h; details[name] = tm
    (OUT / "comparison.json").write_text(json.dumps(
        {"rows": rows, "details": details}, indent=1) + "\n")
    L = ["# P9-J1 预测器对比", "",
         "| 模型 | 输入 | 参数量 | 最佳Epoch | 一致性 Macro-F1 | 一致性 AUROC | 分歧F1 | 分歧Recall | τ=0.95 错误替换率 | τ=0.95 收益捕获 | τ=0.95 机会覆盖 |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        f = lambda v, nd=3: "-" if v is None else f"{v:.{nd}f}"
        L.append(f"| {r['model']} | {r['mode']} | {r['params']/1e3:.0f}k | "
                 f"{r['best_epoch']} | {f(r['agreement_macro_f1'])} | "
                 f"{f(r['agreement_auroc'])} | {f(r['disagreement_f1'])} | "
                 f"{f(r['disagreement_recall'])} | "
                 f"{f(r['error_swap_tau095'])} | {f(r['capture_tau095'])} | "
                 f"{f(r['coverage_tau095'])} |")
    L += ["", "说明：动作模型（J1A）的一致性为“预测动作相等”推导；"
          "τ=0.95 指标在测试集 Max-Quality 参考状态上计算。", ""]
    (OUT / "comparison_table.md").write_text("\n".join(L) + "\n")

    # loss curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=150)
    for name in hist:
        h = hist[name]
        ep = [x["epoch"] for x in h]
        if "train_loss" in h[0]:
            axes[0].plot(ep, [x["train_loss"] for x in h], label=name)
        axes[1].plot(ep, [x["metric"] for x in h], label=name)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Train loss")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Val metric")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(PLOTS / "j1_training_curves.png")
    plt.close(fig)

    # bar: agreement F1 and error-swap
    names = [r["model"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), dpi=150)
    axes[0].bar(names, [r["agreement_macro_f1"] for r in rows], color="#4C72B0")
    axes[0].set_title("Agreement Macro-F1"); axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(names, [r["capture_tau095"] or 0 for r in rows], color="#55A868")
    axes[1].set_title("Oracle-saving capture @ τ=0.95")
    axes[1].grid(axis="y", alpha=0.3)
    axes[2].bar(names, [r["error_swap_tau095"] or 0 for r in rows], color="#C44E52")
    axes[2].set_title("Error-swap rate @ τ=0.95")
    axes[2].grid(axis="y", alpha=0.3)
    for ax in axes:
        ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(PLOTS / "j1_model_comparison.png")
    plt.close(fig)

    # threshold curves for BC_M / B_M
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for name in ("J1B_M", "J1BC_M", "J1A_M"):
        if name not in details:
            continue
        so = details[name]["swap_opportunity"]
        taus = sorted(float(t) for t in so)
        axes[0].plot(taus, [so[str(t)]["error_swap_rate"] for t in taus],
                     "o-", label=name)
        axes[1].plot(taus, [so[str(t)]["capture_ratio"] for t in taus],
                     "o-", label=name)
    axes[0].set_xlabel("Threshold τ"); axes[0].set_ylabel("Error-swap rate")
    axes[1].set_xlabel("Threshold τ"); axes[1].set_ylabel("Saving capture")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend(fontsize=8); ax.set_xscale("log")
    fig.tight_layout(); fig.savefig(PLOTS / "j1_threshold_tradeoff.png")
    plt.close(fig)
    print("\n".join(L))


if __name__ == "__main__":
    main()
