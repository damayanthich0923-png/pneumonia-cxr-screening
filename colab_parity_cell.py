# ---------------------------------------------------------------------------
# Standalone parity cell for Google Colab (no need to retrain the notebook).
# Paste this into ONE cell of a new Colab notebook (Runtime > GPU optional) and run.
# It will ask you to upload two files:
#   1. kaggle.json        (your Kaggle API token)
#   2. best_model.pth     (from dl_artifacts.zip)
# It then uses the same model definition, the same eval_tf preprocessing and the
# same temperature as Milestone2_Pneumonia_Model.ipynb, records the probabilities
# for three paediatric images, and downloads parity_pack.zip.
# Unzip parity_pack.zip into milestone3_app\tests\ on your laptop.
# ---------------------------------------------------------------------------
import os, json, shutil, zipfile, random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
from google.colab import files

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Values copied from the exported config.json
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
TEMPERATURE = 1.2367

# 1. Upload kaggle.json and best_model.pth
print("Select kaggle.json AND best_model.pth (you can pick both at once)")
uploaded = files.upload()
os.makedirs("/root/.kaggle", exist_ok=True)
shutil.copy("kaggle.json", "/root/.kaggle/kaggle.json")
os.chmod("/root/.kaggle/kaggle.json", 0o600)

# 2. Download the paediatric dataset (same source as the notebook)
os.system("kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p /content/data -q")
with zipfile.ZipFile("/content/data/chest-xray-pneumonia.zip") as z:
    z.extractall("/content/data/ped")

# 3. Rebuild the model exactly as build_model("resnet50") in the notebook
model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model.to(DEVICE).eval()

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# 4. Pick two pneumonia images and one normal image from the author's test folder
def real_images(folder):
    return sorted(p for p in Path(folder).rglob("*")
                  if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
                  and "__MACOSX" not in p.parts and not p.name.startswith("._")
                  and p.parent.name.upper() in {"NORMAL", "PNEUMONIA"}
                  and "test" in [x.lower() for x in p.parts])

all_imgs = real_images("/content/data/ped")
pneu = [p for p in all_imgs if p.parent.name.upper() == "PNEUMONIA"]
norm = [p for p in all_imgs if p.parent.name.upper() == "NORMAL"]
rng = random.Random(SEED)
picks = [(p, "PNEUMONIA") for p in rng.sample(pneu, 2)] + [(p, "NORMAL") for p in rng.sample(norm, 1)]

# 5. Record the notebook-side probabilities
OUT = Path("/content/parity_pack")
(OUT / "parity_images").mkdir(parents=True, exist_ok=True)
reference = []
with torch.no_grad():
    for i, (src, label) in enumerate(picks):
        name = f"parity_{i + 1}_{label.lower()}{src.suffix.lower()}"
        shutil.copy(src, OUT / "parity_images" / name)
        x = eval_tf(Image.open(src).convert("RGB")).unsqueeze(0).to(DEVICE)
        logits = model(x).cpu()
        p_raw = F.softmax(logits, dim=1)[0, 1].item()
        p_cal = F.softmax(logits / TEMPERATURE, dim=1)[0, 1].item()
        reference.append({"file": name, "source": src.name, "true_label": label,
                          "prob_pneumonia_raw": p_raw,
                          "prob_pneumonia_calibrated": p_cal})
        print(f"{name:<30} raw={p_raw:.4f} calibrated={p_cal:.4f}")

with open(OUT / "notebook_reference.json", "w") as f:
    json.dump(reference, f, indent=2)

shutil.make_archive("/content/parity_pack", "zip", OUT)
files.download("/content/parity_pack.zip")