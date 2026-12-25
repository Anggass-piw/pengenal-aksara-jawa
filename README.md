# pengenal-aksara-jawa

![Language](https://img.shields.io/badge/Language-Python-3776AB?style=flat-square)
![Category](https://img.shields.io/badge/Domain-Digital%2C%20NLP%20%26%20Keamanan-A855F7?style=flat-square)
![Portfolio](https://img.shields.io/badge/Portfolio-Indonesia%20Applied%20Math-0F172A?style=flat-square)

Pengenal aksara Jawa: dataset citra 20 kelas aksara, preprocessing (crop + resize 32x32), CNN PyTorch, prediksi citra/kanvas, dan aplikasi upload Flask.

![Preview pengenal-aksara-jawa](assets/preview.png)

## Struktur Proyek

```
pengenal-aksara-jawa/
├── .gitignore
├── app.py
├── requirements.txt
├── dataset/
│   ├── aksara_classes/
│   │   ├── ba/
│   │   │   ├── ba_00.png
│   │   │   ├── ba_01.png
│   │   │   ├── ba_02.png
│   │   │   ├── ba_03.png
│   │   │   ├── ba_04.png
│   │   │   ├── ba_05.png
│   │   │   ├── ba_06.png
│   │   │   ├── ba_07.png
│   │   │   ├── ba_08.png
│   │   │   ├── ba_09.png
│   │   │   ├── ba_10.png
│   │   │   ├── ba_11.png
│   │   │   ├── ba_12.png
│   │   │   ├── ba_13.png
│   │   │   ├── ba_14.png
│   │   │   ├── ba_15.png
│   │   │   ├── ba_16.png
│   │   │   ├── ba_17.png
│   │   │   ├── ba_18.png
│   │   │   ├── ba_19.png
│   │   │   ├── ba_20.png
│   │   │   ├── ba_21.png
│   │   │   ├── ba_22.png
│   │   │   ├── ba_23.png
│   │   │   ├── ba_24.png
│   │   │   ├── ba_25.png
│   │   │   ├── ba_26.png
│   │   │   ├── ba_27.png
│   │   │   ├── ba_28.png
│   │   │   ├── ba_29.png
│   │   │   ├── ba_30.png
│   │   │   ├── ba_31.png
│   │   │   ├── ba_32.png
│   │   │   ├── ba_33.png
│   │   ├── ca/
│   │   │   ├── ca_00.png
│   │   │   ├── ca_01.png
│   │   │   ├── ca_02.png
│   │   │   ├── ca_03.png
│   │   │   ├── ca_04.png
│   │   │   ├── ca_05.png
│   │   │   ├── ca_06.png
│   │   │   ├── ca_07.png
│   │   │   ├── ca_08.png
│   │   │   ├── ca_09.png
│   │   │   ├── ca_10.png
│   │   │   ├── ca_11.png
│   │   │   ├── ca_12.png
│   │   │   ├── ca_13.png
│   │   │   ├── ca_14.png
│   │   │   ├── ca_15.png
│   │   │   ├── ca_16.png
│   │   │   ├── ca_17.png
│   │   │   ├── ca_18.png
│   │   │   ├── ca_19.png
│   │   │   ├── ca_20.png
│   │   │   ├── ca_21.png
│   │   │   ├── ca_22.png
│   │   │   ├── ca_23.png
│   │   │   ├── ca_24.png
│   │   │   ├── ca_25.png
│   │   │   ├── ca_26.png
│   │   │   ├── ca_27.png
│   │   │   ├── ca_28.png
│   │   │   ├── ca_29.png
│   │   │   ├── ca_30.png
│   │   │   ├── ca_31.png
│   │   │   ├── ca_32.png
│   │   │   ├── ca_33.png
│   │   ├── da/
│   │   │   ├── da_00.png
│   │   │   ├── da_01.png
│   │   │   ├── da_02.png
│   │   │   ├── da_03.png
```

## Cara Menjalankan

```bash
pip install -r requirements.txt
python src/preprocess_img.py
python src/train_cnn.py
python src/predict_canvas.py
python app.py  # demo CLI; Flask menerima POST /predict (field 'file')
```

Model tersimpan di `models/aksara_cnn.pt`; citra contoh (sintetis) di `dataset/aksara_classes/`.

## Catatan Data

Data di folder `data/` adalah data sintetis/contoh yang dihasilkan dengan seed tetap
agar proyek dapat dijalankan langsung. Ganti dengan data asli (BMKG, BPS, OpenStreetMap,
dsb.) dengan skema kolom yang sama.

## Lisensi

MIT

---

> Bagian dari portofolio **100 Proyek Matematika Terapan & Pemodelan Data Indonesia** oleh [@Anggass-piw](https://github.com/Anggass-piw).
