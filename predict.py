# predict.py (versi diperbaiki)

import tensorflow as tf
import numpy as np
from PIL import Image
import os

# Muat model
model = tf.keras.models.load_model("model_mobil.h5")

# Nama kelas — HARUS SESUAI DENGAN FOLDER DI dataset/
class_names = ['bmw', 'ferrari', 'toyota']  # Sesuaikan urutannya!

def predict_image(img_path):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"File tidak ditemukan: {img_path}")
    
    img = Image.open(img_path).convert("RGB")
    img = img.resize((180, 180))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, 0)
    img_array = img_array / 255.0

    # Dapatkan logits
    logits = model.predict(img_array)
    
    # Konversi ke probabilitas dengan softmax
    probabilities = tf.nn.softmax(logits).numpy()
    
    predicted_class = class_names[np.argmax(probabilities[0])]
    confidence = np.max(probabilities[0]) * 100  # Sekarang antara 0–100%
    return predicted_class, confidence

# === PERIKSA ISI FOLDER DULU ===
test_folder = "dataset/ferrari"
if os.path.exists(test_folder):
    files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"File gambar di {test_folder}:")
    for f in files:
        print(f"  - {f}")
    if files:
        # Ambil file pertama untuk prediksi
        test_image = os.path.join(test_folder, files[0])
        hasil, akurasi = predict_image(test_image)
        print(f"\n✅ Prediksi: {hasil} ({akurasi:.2f}% percaya)")
    else:
        print("❌ Tidak ada file gambar di folder ferrari!")
else:
    print(f"❌ Folder tidak ditemukan: {test_folder}")