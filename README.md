# CLIP + DINOv3 Demo

Bu proje, **CLIP** ve **DINOv3** modellerini kullanarak görsel arama yapmayı sağlayan bir Streamlit uygulamasıdır.

## Özellikler

- 🔍 **Metin ile Görsel Arama**: CLIP modeli kullanarak metin girişi ile benzer görselleri bulma
- 🖼️ **Görsel ile Görsel Arama**: DINOv3 modeli kullanarak yüklenen görsele benzer görselleri bulma
- 📊 **Hızlı Arama**: FAISS indeksleri ile milisaniye seviyesinde arama
- 🎨 **Kullanıcı Dostu Arayüz**: Streamlit ile modern web arayüzü

## Kurulum

### 1. Repository'yi klonlayın
```bash
git clone https://github.com/your-username/dino-clip-demo.git
cd dino-clip-demo
```

### 2. Python sanal ortamı oluşturun
```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# veya
.venv\Scripts\activate     # Windows
```

### 3. Gerekli paketleri yükleyin
```bash
pip install -r requirements.txt
```

### 4. DINOv3 model ağırlığını indirin
DINOv3 model ağırlığını indirip `weights/` klasörüne yerleştirin:

```bash
mkdir -p weights
# Model ağırlığını weights/ klasörüne koyun
# Dosya adı: dinov3_vits16_pretrain_lvd1689m-08c60483.pth
```

### 5. Veri setini hazırlayın
```bash
python prepare_dataset.py
```

### 6. İndeksleri oluşturun
```bash
python build_index.py
```

### 7. Uygulamayı başlatın
```bash
# macOS için OpenMP hatası çözümü
KMP_DUPLICATE_LIB_OK=TRUE streamlit run app.py

# Linux/Windows için
streamlit run app.py
```

Uygulama `http://localhost:8502` adresinde açılacaktır.

## Dosya Yapısı

```
dino-clip-demo/
├── config.py              # Konfigürasyon dosyası
├── weights/               # Model ağırlıkları
│   └── dinov3_vits16_pretrain_lvd1689m-08c60483.pth
├── data/images/           # Görsel veri seti
├── app.py                 # Streamlit uygulaması
├── build_index.py         # İndeks oluşturucu
├── prepare_dataset.py     # Veri seti hazırlayıcı
├── clip.index            # CLIP FAISS indeksi
├── dino.index            # DINOv3 FAISS indeksi
├── paths.txt             # Görsel yolları
└── requirements.txt      # Python paketleri
```

## Kullanım

### Metin ile Arama
1. "Metin → Görsel (CLIP)" sekmesine gidin
2. Arama kutusuna istediğiniz metni yazın (örn: "red car", "building")
3. "Ara" butonuna tıklayın
4. Benzer görseller görüntülenecektir

### Görsel ile Arama
1. "Görsel → Görsel (DINOv3)" sekmesine gidin
2. "Görsel yükle" bölümünden bir görsel seçin
3. "Benzerlerini Bul" butonuna tıklayın
4. Benzer görseller görüntülenecektir

## Teknoloji Stack

- **CLIP**: OpenAI'ın çok modlu (metin-görsel) modeli
- **DINOv3**: Meta'nın self-supervised vision modeli
- **FAISS**: Facebook'un hızlı benzerlik arama kütüphanesi
- **Streamlit**: Web uygulaması framework'ü
- **PyTorch**: Derin öğrenme framework'ü
- **timm**: PyTorch Image Models kütüphanesi

## Konfigürasyon

Tüm ayarlar `config.py` dosyasında merkezi olarak yönetilir:

- Model yolları
- Veri dizinleri
- İndeks dosya yolları
- Model isimleri

## Performans

- **CLIP**: ~50ms embedding süresi
- **DINOv3**: ~100ms embedding süresi
- **FAISS Arama**: <1ms (50 görsel için)
- **Bellek Kullanımı**: ~2GB (her iki model için)

## Lisans

Bu proje MIT lisansı altında yayınlanmıştır.

## Katkıda Bulunma

1. Projeyi fork edin
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some amazing feature'`)
4. Branch'inizi push edin (`git push origin feature/amazing-feature`)
5. Pull Request oluşturun

## Teşekkürler

- OpenAI CLIP modeli için
- Meta DINOv3 modeli için  
- Facebook FAISS kütüphanesi için
- Streamlit ekibi için

---

⭐ Beğendiyseniz yıldız vermeyi unutmayın!
