import streamlit as st, torch, faiss
from PIL import Image
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from config import *

st.set_page_config(page_title="CLIP Demo", layout="wide")

try:
    paths = [p.strip() for p in open(PATHS_FILE).read().splitlines() if p.strip()]
except FileNotFoundError:
    st.error("paths.txt bulunamadı. Önce 'python build_index.py' çalıştırın.")
    st.stop()

# Modeller
clip_model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE).eval()
clip_proc  = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)

# İndeksler
clip_index = faiss.read_index(str(CLIP_INDEX_PATH))

@torch.inference_mode()
def clip_text_embed(text):
    t = clip_proc(text=[text], return_tensors="pt", padding=True).to(DEVICE)
    v = clip_model.get_text_features(**t)
    v = v / v.norm(dim=-1, keepdim=True)
    return v.squeeze().float().cpu().numpy()

@torch.inference_mode()
def clip_img_embed(img: Image.Image):
    x = clip_proc(images=img, return_tensors="pt").to(DEVICE)
    v = clip_model.get_image_features(**x)
    v = v / v.norm(dim=-1, keepdim=True)
    return v.squeeze().float().cpu().numpy()

# DINOv3 yerel model yükleme
import timm
dino_model = timm.create_model(DINO_MODEL_NAME, pretrained=False, num_classes=0)
checkpoint = torch.load(DINO_WEIGHTS_PATH, map_location='cpu')
dino_model.load_state_dict(checkpoint, strict=False)
dino_model = dino_model.to(DEVICE).eval()

# DINOv3 transform
from torchvision import transforms
dino_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# İndeksler (dino.index'i de yükle)
try:
    dino_index = faiss.read_index(str(DINO_INDEX_PATH))
except:
    st.error("dino.index bulunamadı. build_index.py'de DINOv3 kısmını da aktif etmelisiniz.")
    dino_index = None

@torch.inference_mode()
def dino_img_embed(img: Image.Image):
    x = dino_transform(img).unsqueeze(0).to(DEVICE)
    y = dino_model(x)
    y = y / y.norm(dim=-1, keepdim=True)
    return y.squeeze().float().cpu().numpy()

def show_results(I, title):
    st.subheader(title)
    n = len(I[0])
    cols = st.columns(min(5, n))
    for i, idx in enumerate(I[0]):
        with cols[i % len(cols)]:
            st.image(paths[idx], use_container_width=True)
            st.caption(paths[idx].split("/")[-1])

st.title("CLIP (Text→Image) + DINOv3 (Image→Image) – Hızlı Demo")

tab1, tab2 = st.tabs(["Metin → Görsel (CLIP)", "Görsel → Görsel (DINOv3)"])

with tab1:
    q = st.text_input("Arama metni", "red car on a street")
    k = st.slider("Kaç sonuç?", 5, 30, 10, key="k_txt")
    if st.button("Ara", type="primary"):
        qv = clip_text_embed(q).astype("float32")[None, :]
        D, I = clip_index.search(qv, k)
        show_results(I, "Sonuçlar (CLIP)")


with tab2:
    if dino_index is None:
        st.warning("DINOv3 indeksi bulunamadı. Şimdilik CLIP ile görsel arama yapabilirsiniz.")
        up = st.file_uploader("Görsel yükle (JPG/PNG)", type=["jpg","jpeg","png"])
        k2 = st.slider("Kaç sonuç?", 5, 30, 10, key="k_img")
        if up and st.button("Benzerlerini Bul (CLIP ile)", type="primary"):
            img = Image.open(up).convert("RGB")
            st.image(img, caption="Sorgu", use_container_width=True)
            qv = clip_img_embed(img).astype("float32")[None, :]
            D, I = clip_index.search(qv, k2)
            show_results(I, "Benzer Görseller (CLIP)")
    else:
        up = st.file_uploader("Görsel yükle (JPG/PNG)", type=["jpg","jpeg","png"])
        k2 = st.slider("Kaç sonuç?", 5, 30, 10, key="k_img")
        if up and st.button("Benzerlerini Bul", type="primary"):
            img = Image.open(up).convert("RGB")
            st.image(img, caption="Sorgu", use_container_width=True)
            qv = dino_img_embed(img).astype("float32")[None, :]
            D, I = dino_index.search(qv, k2)
            show_results(I, "Benzer Görseller (DINOv3)")
