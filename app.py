import json
from datetime import datetime
from pathlib import Path
from threading import Lock

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, render_template, request, jsonify

import load_data as ld
from retinal_common import build_transfer, IMAGENET_MEAN, IMAGENET_STD
from training_jobs import TrainingJobs, COMMANDS

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # reject uploads over 16 MB
HERE = Path(__file__).parent

# Must match SIZE in transfer_retinal.py
TRANSFER_SIZE = 160

NAMES = {"perceptron": "Perceptron", "mlp": "MLP", "ann": "ANN", "cnn": "CNN", "rnn": "RNN",
         "lstm": "LSTM", "gru": "GRU", "resnet50": "ResNet50",
         "efficientnet_b0": "EfficientNet-B0", "convnext_tiny": "ConvNeXt-Tiny"}


def mod(id, group, title, file, text, how):
    return dict(id=id, group=group, title=title, file=file, text=text, how=how, ready=False)


D, B, M = "Data & Results", "Baselines", "Deep Models"
MODULES = [
    mod("load", D, "Load Dataset", "load_data.py",
        "Reads the retinal images and label files and checks they match.",
        ["3,200 fundus images in official train / val / test splits",
         "Target: Disease_Risk (0 = normal, 1 = abnormal)",
         "About 79% abnormal in every split, so we judge by recall and F1"]),
    mod("eda", D, "EDA", "Retinal_Explore.py",
        "Charts that show what the data looks like.",
        ["Class balance per split", "Most common conditions",
         "Original image sizes and sample images"]),
    mod("compare", D, "Compare", "compare.py",
        "All models side by side in one table.",
        ["Accuracy, recall, macro-F1 and parameter count"]),
    mod("and", B, "AND Gate", "and_perceptron.py",
        "A single neuron learns the AND truth table.",
        ["One straight line separates the outputs", "Trained live when you open this page"]),
    mod("or", B, "OR Gate", "or_perceptron.py",
        "The same neuron learns OR.",
        ["Also linearly separable", "Trained live when you open this page"]),
    mod("xor", B, "XOR MLP", "xor_mlp.py",
        "One neuron fails on XOR; a hidden layer fixes it.",
        ["Single perceptron: never reaches 0 errors",
         "MLP (2 -> 4 -> 1) solves all four rows"]),
    mod("perceptron", B, "Perceptron", "perceptron_retinal.py",
        "One neuron on 32x32 greyscale pixels.",
        ["1,024 inputs, one output", "Learns a single straight decision line"]),
    mod("mlp", B, "MLP", "mlp_retinal.py",
        "Flattened 32x32 image through two hidden layers.",
        ["ReLU, dropout 0.3, He initialisation", "Leans towards predicting abnormal"]),
    mod("ann", B, "ANN", "ann_retinal.py",
        "A deeper network with class weights and batch normalisation.",
        ["Three variants compared on validation F1", "Best of the small baseline models on macro-F1"]),
    mod("cnn", M, "CNN", "cnn_retinal.py",
        "A small convolutional network on 128x128 colour images.",
        ["Four conv blocks with batch normalisation",
         "Flip and rotation augmentation on training images only"]),
    mod("rnn", M, "RNN", "rnn_retinal.py",
        "Reads the image row by row.",
        ["32 time steps of 32 pixel values", "Plain RNN forgets early rows"]),
    mod("lstm", M, "LSTM", "lstm_retinal.py",
        "An RNN with memory cells, reading the image row by row.",
        ["Same input as the RNN", "Gates decide what to remember"]),
    mod("gru", M, "GRU", "GRU_retinal.py",
        "A lighter gated RNN, reading the image row by row.",
        ["Same input as the RNN and LSTM", "Fewer gates than the LSTM, so fewer parameters"]),
    mod("resnet50", M, "ResNet50", "ResNet_retinal.py",
        f"Pretrained ResNet50 fine-tuned on {TRANSFER_SIZE}x{TRANSFER_SIZE} colour images.",
        ["Residual connections; ImageNet weights",
         "Head trained first, then the whole network"]),
    mod("efficientnet_b0", M, "EfficientNet-B0", "EfficientNet_retinal.py",
        f"A small pretrained network that scales depth, width and resolution together, on {TRANSFER_SIZE}x{TRANSFER_SIZE} colour images.",
        ["Fewest parameters of the pretrained models", "Same two-phase fine-tuning"]),
    mod("convnext_tiny", M, "ConvNeXt-Tiny", "convnext_retinal.py",
        f"A modern convolutional network with Transformer-style design choices, on {TRANSFER_SIZE}x{TRANSFER_SIZE} colour images.",
        ["Pretrained on ImageNet", "Same two-phase fine-tuning"]),
]

# ---------------------------------------------------------------- live models
_small = np.load(HERE / "data" / "retinal_32.npz")["X_train"].astype(np.float32) / 255.0
MEAN32, STD32 = float(_small.mean()), float(_small.std())     # train statistics, as in training
del _small


def build_mlp():
    return nn.Sequential(nn.Linear(1024, 256), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(128, 2))


def build_ann():
    layers, prev = [], 1024
    for s in (512, 256, 128):
        layers += [nn.Linear(prev, s), nn.BatchNorm1d(s), nn.ReLU(), nn.Dropout(0.3)]
        prev = s
    layers.append(nn.Linear(prev, 2))
    return nn.Sequential(*layers)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                         nn.ReLU(), nn.MaxPool2d(2))


def build_cnn():
    return nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 128),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.4),
                         nn.Linear(128, 2))


class SeqNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        cell = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
        self.rnn = cell(32, 64, batch_first=True)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(self.drop(out[:, -1]))


BUILDERS = {"mlp": build_mlp, "ann": build_ann,
            "rnn": lambda: SeqNet("RNN"), "lstm": lambda: SeqNet("LSTM"),
            "gru": lambda: SeqNet("GRU")}
TRANSFER = ("resnet50", "efficientnet_b0", "convnext_tiny")
LIVE = ["perceptron", "mlp", "ann", "cnn", "rnn", "lstm", "gru", *TRANSFER]
_cache = {}

SCRIPT_NAMES = {"resnet50": "ResNet_retinal", "efficientnet_b0": "EfficientNet_retinal",
                "convnext_tiny": "convnext_retinal", "gru": "GRU_retinal"}


def training_done(model, status):
    _cache.pop(model, None)    # forget the old weights so predictions use the newly trained model


jobs = TrainingJobs(HERE, on_done=training_done)


def get_model(mid):
    """Return the loaded model, or an error message string."""
    if mid in _cache:
        return _cache[mid]
    if mid == "perceptron":
        path = HERE / "models" / "perceptron.npz"
        if not path.exists():
            return "perceptron.npz not found. Add the np.savez line to perceptron_retinal.py and run it again."
        d = np.load(path)
        _cache[mid] = (d["w"], float(d["b"]))
        return _cache[mid]
    path = HERE / "models" / f"{mid}.pt"
    if not path.exists():
        script = SCRIPT_NAMES.get(mid, f"{mid}_retinal")
        return f"models/{mid}.pt not found. Run {script}.py first."
    if mid in TRANSFER:
        net, _ = build_transfer(mid, pretrained=False)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state"])
        net.eval()
        _cache[mid] = net
        return net
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if mid == "cnn":
        net = build_cnn()
        net.load_state_dict(obj["state"])
        net.eval()
        _cache[mid] = (net, obj["mean"], obj["std"])
    else:
        net = BUILDERS[mid]()
        obj = {k.replace("lstm.", "rnn.", 1): v for k, v in obj.items()}   # lstm_retinal.py named this layer "lstm"
        net.load_state_dict(obj)
        net.eval()
        _cache[mid] = net
    return _cache[mid]


def classify(mid, img, model):
    if mid in TRANSFER:
        a = np.array(img.convert("RGB").resize((TRANSFER_SIZE, TRANSFER_SIZE),
                                               resample=Image.BILINEAR, reducing_gap=2.0))
        x = torch.from_numpy(a).permute(2, 0, 1).float().unsqueeze(0) / 255
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        with torch.no_grad():
            p = torch.softmax(model(x), 1)[0].numpy()
        return float(p[0]), float(p[1])

    if mid == "cnn":
        net, mean, std = model
        a = np.array(img.convert("RGB").resize((128, 128), resample=Image.BILINEAR, reducing_gap=2.0))
        x = torch.from_numpy(a).permute(2, 0, 1).float() / 255
        x = ((x - mean) / std).unsqueeze(0)
        with torch.no_grad():
            p = torch.softmax(net(x), 1)[0].numpy()
        return float(p[0]), float(p[1])

    g = np.array(img.convert("L").resize((32, 32), resample=Image.BILINEAR, reducing_gap=2.0),
                 dtype=np.float32) / 255.0
    g = ((g - MEAN32) / STD32).astype(np.float32)
    if mid == "perceptron":
        w, b = model
        z = float(g.reshape(-1) @ w + b)
        z = float(np.clip(z, -50, 50))               # avoid exp overflow
        p1 = 1 / (1 + np.exp(-z))                    # rough confidence from the neuron's score
        return 1 - p1, p1
    x = torch.from_numpy(g.reshape(1, -1) if mid in ("mlp", "ann") else g[None])
    with torch.no_grad():
        p = torch.softmax(model(x), 1)[0].numpy()
    return float(p[0]), float(p[1])


def model_file(mid):
    name = "perceptron.npz" if mid == "perceptron" else f"{mid}.pt"
    return HERE / "models" / name

@app.route("/predict", methods=["POST"])
def predict():
    mid = request.form.get("model", "")
    f = request.files.get("image")
    if mid not in LIVE:
        return jsonify(ready=False, message="This page has no image model.")
    if f is None:
        return jsonify(ready=False, message="No image received.")
    try:
        img = Image.open(f.stream)
        img.load()
    except Exception:
        return jsonify(ready=False, message="Could not read that file as an image.")
    model = get_model(mid)
    if isinstance(model, str):
        return jsonify(ready=False, message=model)
    normal, abnormal = classify(mid, img, model)
    return jsonify(ready=True, label="Abnormal" if abnormal >= 0.5 else "Normal",
                   normal=normal, abnormal=abnormal)

@app.after_request
def no_cache(response):
    """Never let the browser reuse an old answer for the API or for predictions."""
    if request.path.startswith("/api/") or request.path == "/predict":
        response.headers["Cache-Control"] = "no-store"
    return response

# ---------------------------------------------------------------- results + training
def load_results():
    """Read every results/*.json and give the keys the dashboard expects."""
    results = {}
    for f in (HERE / "results").glob("*.json"):
        if f.stem == "all_models":
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        # newer scripts save different key names; map them to what the dashboard reads
        if "recall_normal" not in r and "specificity" in r:
            r["recall_normal"] = r["specificity"]       # specificity = recall of the normal class
        if "recall_abnormal" not in r and "recall" in r:
            r["recall_abnormal"] = r["recall"]
        if "parameters" not in r and "params" in r:
            r["parameters"] = r["params"]
        r["model"] = NAMES.get(f.stem, r.get("model", f.stem))
        results[f.stem] = r
    return results


@app.route("/api/results")
def api_results():
    return jsonify(load_results())


@app.route("/api/training")
def training_status():
    return jsonify(job=jobs.snapshot())


@app.route("/api/training/<mid>", methods=["POST"])
def start_training(mid):
    if mid not in COMMANDS:
        return jsonify(error="This model cannot be trained from the dashboard."), 404
    config = request.get_json(silent=True)
    epochs = config.get("epochs") if isinstance(config, dict) else None
    if type(epochs) is not int or not 1 <= epochs <= 500:
        return jsonify(error="Choose a whole number of epochs from 1 to 500."), 400
    if not jobs.start(mid, epochs):
        return jsonify(error="A model is already training. Wait for it to finish."), 409
    return jsonify(job=jobs.snapshot()), 202


# ---------------------------------------------------------------- gate demos
_gates = {}


def run_gate(name):
    if name in _gates:
        return _gates[name]
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array({"and": [0, 0, 0, 1], "or": [0, 1, 1, 1], "xor": [0, 1, 1, 0]}[name])
    rng = np.random.default_rng(42)
    w, b, lr = rng.normal(size=2), 0.0, 0.1
    history = []
    for _ in range(100):
        errors = 0
        for xi, t in zip(X, y):
            err = int(t) - int(xi @ w + b >= 0)
            if err:
                w = w + lr * err * xi
                b = b + lr * err
                errors += 1
        history.append(errors)
        if errors == 0:
            break
    rows = [{"x": [int(v) for v in xi], "actual": int(t), "perceptron": int(xi @ w + b >= 0)}
            for xi, t in zip(X, y)]
    out = {"rows": rows, "history": history, "solved": history[-1] == 0,
           "epochs": len(history), "w": [round(float(v), 2) for v in w], "b": round(float(b), 2)}
    if name == "xor":
        torch.manual_seed(42)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32).view(-1, 1)
        net = nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Sigmoid())
        opt = torch.optim.Adam(net.parameters(), lr=0.05)
        for _ in range(500):
            opt.zero_grad()
            loss = nn.BCELoss()(net(Xt), yt)
            loss.backward()
            opt.step()
        with torch.no_grad():
            prob = net(Xt).view(-1).tolist()
        for r, p in zip(rows, prob):
            r["mlp_prob"] = round(p, 3)
            r["mlp"] = int(p > 0.5)
        out["mlp_loss"] = round(float(loss.item()), 4)
    _gates[name] = out
    return out


@app.route("/gate/<name>")
def gate(name):
    if name not in ("and", "or", "xor"):
        return jsonify(error="unknown gate"), 404
    return jsonify(run_gate(name))


# ---------------------------------------------------------------- page
@app.route("/")
def index():
    splits = []
    for s in ld.SPLITS:
        df = ld.load_labels(s)
        ab = int(df["Disease_Risk"].sum())
        splits.append(dict(name=s, total=len(df), normal=len(df) - ab,
                           abnormal=ab, pct=round(100 * ab / len(df), 1)))
    total = sum(x["total"] for x in splits)
    ab = sum(x["abnormal"] for x in splits)
    charts = [p.name for p in sorted((HERE / "static" / "charts").glob("*.png"))]

    results = load_results()
    for x in MODULES:
        if x["id"] in ("load", "eda", "and", "or", "xor") or x["id"] in results:
            x["ready"] = True
        if x["id"] == "compare":
            x["ready"] = bool(results)

    data = dict(splits=splits, total=total, pct=round(100 * ab / total, 1),
                charts=charts, results=results)
    return render_template("dashboard.html", modules=MODULES, data=data)


if __name__ == "__main__":
    app.run(debug=True)