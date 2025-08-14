# Model yolları ve konfigürasyon
import os
from pathlib import Path

# Ana dizin
BASE_DIR = Path(__file__).parent

# Model ağırlık dosyaları
WEIGHTS_DIR = BASE_DIR / "weights"
DINO_WEIGHTS_PATH = WEIGHTS_DIR / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"

# Veri dizinleri
DATA_DIR = BASE_DIR / "data"
IMG_DIR = DATA_DIR / "images"

# İndeks dosyaları
CLIP_INDEX_PATH = BASE_DIR / "clip.index"
DINO_INDEX_PATH = BASE_DIR / "dino.index"
PATHS_FILE = BASE_DIR / "paths.txt"

# Model isimleri
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DINO_MODEL_NAME = "vit_small_patch16_224"

# Device
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
