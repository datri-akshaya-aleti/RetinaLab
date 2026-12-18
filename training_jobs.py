"""Run one training job at a time from the dashboard and report its progress."""
import json
import os
import re
import subprocess
import sys
from collections import deque
from threading import Lock, Thread

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")      # colour codes some libraries print
EPOCH_LINE = re.compile(r"epoch\W+(\d+)", re.IGNORECASE)

# What to run for each model. Only these fixed commands can ever be started.
COMMANDS = {
    "perceptron": ["perceptron_retinal.py"],
    "mlp": ["mlp_retinal.py"],
    "ann": ["ann_retinal.py"],
    "cnn": ["cnn_retinal.py"],
    "rnn": ["rnn_retinal.py"],
    "lstm": ["lstm_retinal.py"],
    "gru": ["GRU_retinal.py"],
    "resnet50": ["transfer_retinal.py", "resnet50"],
    "efficientnet_b0": ["transfer_retinal.py", "efficientnet_b0"],
    "convnext_tiny": ["transfer_retinal.py", "convnext_tiny"],
}


class TrainingJobs:
    def __init__(self, root, on_done=None):
        self.root = root
        self.on_done = on_done          # called when a job ends
        self.lock = Lock()
        self.job = None

    def start(self, model, epochs):
        """Start training. Returns False if another job is already running."""
        with self.lock:
            if self.job and self.job["status"] == "running":
                return False
            self.job = {"model": model, "epochs": epochs, "status": "running",
                        "lines": deque(maxlen=14)}
        Thread(target=self._run, args=(model, epochs), daemon=True).start()
        return True

    def snapshot(self):
        with self.lock:
            if not self.job:
                return None
            return {**self.job, "lines": list(self.job["lines"])}

    def _log(self, text):
        with self.lock:
            self.job["lines"].append(text)

    def _run(self, model, epochs):
        status = "failed"
        seen = 0                                      # the highest epoch number the script really printed
        try:
            env = {**os.environ, "EPOCHS": str(epochs), "PYTHONIOENCODING": "utf-8"}
            command = [sys.executable, "-u", *COMMANDS[model]]
            with subprocess.Popen(command, cwd=self.root, env=env, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                  errors="replace") as process:
                for line in process.stdout:
                    text = ANSI.sub("", line).strip()
                    if text:
                        self._log(text)
                        found = EPOCH_LINE.findall(text)
                        if found:
                            seen = max(seen, int(found[0]))
                if process.wait() == 0:
                    status = "completed"
            if status == "completed":
                self._after_training(model, epochs, seen)
        except (OSError, ValueError) as error:
            status = "failed"
            self._log(str(error))
        finally:
            try:
                if self.on_done:
                    self.on_done(model, status)      # 1. forget the old model first
            finally:
                with self.lock:
                    self.job["status"] = status      # 2. then tell the page we are done

    def _after_training(self, model, requested, seen):
        # The epochs written down are the ones the script really ran, not just the ones requested.
        actual = seen or requested
        if seen and seen != requested:
            self._log(f"Note: this script ran {seen} epochs, not the {requested} you typed. "
                      f"It does not read the epochs setting yet.")
        path = self.root / "results" / f"{model}.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            data["epochs"] = actual
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        # Tidy the key names in every results file and redraw the comparison chart.
        self._log("Updating the comparison table and chart...")
        try:
            subprocess.run([sys.executable, "compare.py"], cwd=self.root,
                           capture_output=True, timeout=300)
        except (OSError, subprocess.SubprocessError):
            pass