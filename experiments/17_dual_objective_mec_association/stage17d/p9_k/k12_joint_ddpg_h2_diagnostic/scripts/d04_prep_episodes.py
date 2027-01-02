#!/usr/bin/env python3
"""Select deterministic stratified historical H2 episodes for cross-expert action replay (diagnosis 4/5)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import d_common as dc

def main():
    dc.ensure_dirs(); rng = np.random.default_rng(42)
    mapping, _ = dc.load_mapping()
    osrows = [json.loads(l) for l in Path(dc.MODELS["h2"]["run_dir"], "offline_states.jsonl").read_text().splitlines() if l.strip()]
    os_eps = sorted(set(int(r["episode"]) for r in osrows))
    selected = {}; meta = []
    for st, (lo, hi) in dc.STAGES_DEF.items():
        eps_stage = list(range(lo, hi + 1))
        chosen = [e for e in os_eps if lo <= e <= hi][:6]
        # fill to 6 episodes, prioritizing map diversity
        rest = [e for e in eps_stage if e not in chosen]
        # group by map deterministic order
        by_map = {}
        for e in rest: by_map.setdefault(mapping[e]["map"], []).append(e)
        maps = sorted(by_map)
        rng.shuffle(maps)
        ptr = {m: 0 for m in maps}
        used_maps = [mapping[e]["map"] for e in chosen]
        while len(chosen) < 6 and any(ptr[m] < len(by_map[m]) for m in maps):
            # pick map with fewest selections so far
            m = min(maps, key=lambda x: (used_maps.count(x), maps.index(x)))
            if ptr[m] < len(by_map[m]):
                e = by_map[m][ptr[m]]; ptr[m] += 1
                if e not in chosen: chosen.append(e); used_maps.append(m)
            else:
                # advance any available
                avail = [mm for mm in maps if ptr[mm] < len(by_map[mm])]
                if not avail: break
                e = by_map[avail[0]][ptr[avail[0]]]; ptr[avail[0]] += 1
                if e not in chosen: chosen.append(e); used_maps.append(mapping[e]["map"])
        chosen = sorted(chosen[:6])
        for e in chosen:
            selected[int(e)] = {"episode": int(e), "stage": st, "map": mapping[e]["map"], "task_id": mapping[e]["task_id"], "task_order": int(mapping[e]["task_order"]),
                                "from_offline_states_ep": bool(e in os_eps)}
            meta.append(selected[int(e)])
    out = {"time": dc.now_bjt(), "seed": 42, "selection_method": "Include H2 offline_states checkpoint episodes when in stage; fill to 6 episodes/stage (36 total) prioritizing map diversity; deterministic seed42; fixed historical trajectories only.",
           "n_episodes": len(meta), "episodes": meta, "selected_set": sorted(selected)}
    dc.write_json_atomic(dc.CACHE / "selected_episodes.json", out)
    dc.write_json_atomic(dc.DATA / "selected_episodes_summary.json", {k: out[k] for k in ("time", "seed", "selection_method", "n_episodes", "episodes")})
    print(json.dumps({"ok": True, "n_episodes": len(meta), "episodes": [x["episode"] for x in meta], "maps": sorted(set(x["map"] for x in meta)), "stages": {st: sum(1 for x in meta if x["stage"] == st) for st in dc.STAGES_DEF}}, ensure_ascii=False, indent=1))
    return 0

if __name__ == "__main__":
    sys.exit(main())
