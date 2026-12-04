from PIL import Image
import load_data as ld
from app import get_model, classify

MODELS = ["perceptron", "mlp", "ann", "cnn", "rnn", "lstm"]
df = ld.load_labels("test")
files = {p.stem: p for p in ld.image_files("test")}

loaded = {}
for m in MODELS:
    model = get_model(m)
    if isinstance(model, str):
        print(m, "->", model)
    else:
        loaded[m] = model

stats = {m: dict(correct=0, abn=0, good_normal=[]) for m in loaded}
for i, (rid, y) in enumerate(zip(df["ID"], df["Disease_Risk"]), 1):
    img = Image.open(files[str(rid)])
    img.load()
    for m, model in loaded.items():
        _, a = classify(m, img, model)
        p = int(a >= 0.5)
        s = stats[m]
        s["correct"] += int(p == y)
        s["abn"] += p
        if y == 0 and p == 0 and len(s["good_normal"]) < 3:
            s["good_normal"].append(files[str(rid)].name)
    if i % 160 == 0:
        print(f"{i}/{len(df)} images done")

print("\nmodel        accuracy   predicted abnormal   normal images it gets right")
for m, s in stats.items():
    print(f"{m:<11}  {s['correct'] / len(df):.3f}      {s['abn']:>3}/640            {s['good_normal']}")