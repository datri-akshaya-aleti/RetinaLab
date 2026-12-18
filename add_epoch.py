"""One-time helper: write the number of epochs into each results file that does not have it yet."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).parent
SCRIPTS = {"perceptron": "perceptron_retinal.py", "mlp": "mlp_retinal.py", "ann": "ann_retinal.py",
           "cnn": "cnn_retinal.py", "rnn": "rnn_retinal.py", "lstm": "lstm_retinal.py",
           "gru": "GRU_retinal.py"}
MANUAL = {}      # if a script cannot be read automatically, type the number here, e.g. {"cnn": 30}

# finds lines like:  EPOCHS = 30   |   EPOCHS, BATCH, LR = 30, 64, 1e-3   |   EPOCHS = int(os.environ.get("EPOCHS", 30))
PATTERN = re.compile(
    r"^\s*\w*EPOCHS\w*\s*(?:,[\w\s,]+)?=\s*(?:int\(\s*os\.environ\.get\(\s*[\"']EPOCHS[\"']\s*,\s*)?(\d+)",
    re.IGNORECASE | re.MULTILINE)

for model, script in SCRIPTS.items():
    path = ROOT / "results" / f"{model}.json"
    if not path.is_file():
        print(f"{model}: no results file yet, skipped")
        continue
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("epochs"):
        print(f"{model}: already has epochs = {data['epochs']}")
        continue
    epochs, source = MANUAL.get(model), "typed in MANUAL"
    if epochs is None and (ROOT / script).is_file():
        found = PATTERN.search((ROOT / script).read_text(encoding="utf-8", errors="replace"))
        if found:
            epochs, source = int(found.group(1)), f"read from {script}"
    if epochs is None:
        print(f"{model}: could not find the number of epochs. Type it in MANUAL at the top and run again.")
        continue
    data["epochs"] = epochs
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"{model}: epochs = {epochs} ({source})")