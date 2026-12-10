import json
from pathlib import Path

for f in Path("results").glob("*.json"):
    if f.stem == "all_models":
        continue
    r = json.loads(f.read_text())
    if "recall_normal" not in r and "specificity" in r:
        r["recall_normal"] = r["specificity"]      # specificity = recall of the normal class
    if "recall_abnormal" not in r and "recall" in r:
        r["recall_abnormal"] = r["recall"]
    if "parameters" not in r and "params" in r:
        r["parameters"] = r["params"]
    f.write_text(json.dumps(r, indent=2))
    print("fixed", f.name)