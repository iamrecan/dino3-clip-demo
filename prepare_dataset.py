import os, requests, time, random
from pathlib import Path
from config import IMG_DIR

# 50 adet çeşitli fotoğrafı Lorem Picsum'dan indirir (API anahtarı gerektirmez).
# Not: Ticari kullanım için lütfen lisans koşullarını kendiniz doğrulayın.
# Bu demo, hızlı prototipleme amaçlıdır.

IMG_DIR.mkdir(parents=True, exist_ok=True)

# Farklı kategorileri taklit etmek için farklı "id" listeleri seçiyoruz.
# Lorem Picsum id aralığı geniştir; burada sabit ama çeşitli bir set veriyoruz.
IDS = [
    0, 10, 14, 20, 25, 29, 30, 33, 36, 39,
    40, 41, 42, 43, 44, 45, 46, 47, 48, 49,
    50, 55, 57, 58, 60, 62, 63, 64, 66, 67,
    70, 72, 73, 74, 76, 77, 78, 80, 82, 83,
    84, 85, 86, 88, 90, 92, 93, 95, 96, 100
]

# Boyut (px) – DINOv3/CLIP için 512 iyi bir denge
W, H = 512, 512

def download_one(i, pid):
    url = f"https://picsum.photos/id/{pid}/{W}/{H}"
    out = IMG_DIR / f"img_{i:03d}_id{pid}.jpg"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        out.write_bytes(r.content)
        print("OK:", out)
    except Exception as e:
        print("FAIL:", pid, e)

if __name__ == "__main__":
    print("Downloading 50 images to", IMG_DIR.resolve())
    # Karışıklık için ID'leri kar
    random.seed(42)
    ids = IDS[:]
    random.shuffle(ids)
    for i, pid in enumerate(ids[:50], start=1):
        download_one(i, pid)
        time.sleep(0.2)  # servise nazik ol
    print("Done.")
