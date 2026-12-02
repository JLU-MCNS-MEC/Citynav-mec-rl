import json, hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/".."/"p6"))
from tasks_p6 import splits
s=splits(); out=Path(__file__).resolve().parents[1]/"configs"; out.mkdir(exist_ok=True)
def dump(name, tasks):
    ids=[int(t["index"]) for t in tasks]
    (out/name).write_text(json.dumps(tasks,indent=2))
    return ids
tr=dump("train_tasks.json",s["train"]); dv=dump("dev300_tasks.json",s["dev300"])
assert len(tr)==4000 and len(dv)==300
assert not (set(tr)&set(dv))
h=hashlib.sha256(json.dumps({"train":tr,"dev300":dv}).encode()).hexdigest()
(out/"task_order_hash.json").write_text(json.dumps({"train":tr,"dev300":dv,"sha256":h},indent=2))
print("train",len(tr),"dev300",len(dv),"overlap",len(set(tr)&set(dv)),"hash",h)
