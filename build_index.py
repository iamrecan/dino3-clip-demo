from pathlib import Path
import torch, faiss
from PIL import Image
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from torchvision import transforms
import timm
from config import *

if not IMG_DIR.exists():
    raise SystemExit("data/images klasörü bulunamadı. Önce 'python prepare_dataset.py' çalıştırın.")

# 1) CLIP (metin<->görsel için)
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
clip_proc  = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

# 2) DINOv3 yerel model (görsel<->görsel için)
dino_model = timm.create_model(DINO_MODEL_NAME, pretrained=False, num_classes=0)
checkpoint = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
dino_model.load_state_dict(checkpoint, strict=False)
dino_model = dino_model.to(DEVICE).eval()

# DINOv3 transform
dino_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

paths = sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".jpg",".png",".jpeg"}])
if len(paths) == 0:
    raise SystemExit("data/images boş görünüyor. Lütfen görüntü ekleyin veya 'python prepare_dataset.py' çalıştırın.")

clip_vecs, dino_vecs = [], []

@torch.inference_mode()
def embed_clip_img(p):
    im = Image.open(p).convert("RGB")
    inp = clip_proc(images=im, return_tensors="pt").to(DEVICE)
    v = clip_model.get_image_features(**inp)
    v = v / v.norm(dim=-1, keepdim=True)
    return v.squeeze().float().cpu().numpy()

@torch.inference_mode()
def embed_dino_img(p):
    im = Image.open(p).convert("RGB")
    x = dino_transform(im).unsqueeze(0).to(DEVICE)
    v = dino_model(x)
    v = v / v.norm(dim=-1, keepdim=True)
    return v.squeeze().float().cpu().numpy()

for p in paths:
    clip_vecs.append(embed_clip_img(p))
    dino_vecs.append(embed_dino_img(p))

clip_mat = np.stack(clip_vecs).astype("float32")
dino_mat = np.stack(dino_vecs).astype("float32")

# FAISS (cosine için inner-product; vektörler normalize edildi)
clip_index = faiss.IndexFlatIP(clip_mat.shape[1])
dino_index = faiss.IndexFlatIP(dino_mat.shape[1])
clip_index.add(clip_mat)
dino_index.add(dino_mat)

faiss.write_index(clip_index, str(CLIP_INDEX_PATH))
faiss.write_index(dino_index, str(DINO_INDEX_PATH))
with open(PATHS_FILE,"w") as f:
    for p in paths: f.write(str(p)+"\n")
print("OK: clip.index, dino.index ve paths.txt oluşturuldu.")
