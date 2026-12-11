# Cari Game Steam — FastAPI Backend

Layanan inferensi REST API untuk model klasifikasi rating game Steam (`model_rating_steam.pkl`).

## Persyaratan

- Python 3.10+
- File `model_rating_steam.pkl` berada di root repository (`../model_rating_steam.pkl` relatif terhadap folder `backend/`) atau ditentukan lewat environment variable `MODEL_PATH`.

## Menjalankan Server

Dari root repository:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

Atau dari dalam folder `backend/`:

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

## Endpoint

- `GET /health` — Status server (`{"status": "ok"}`)
- `GET /api/v1/schema` — Daftar 56 fitur, genre, platform, kategori, 4 model, dan 3 kelas label
- `GET /api/v1/metrics` — Metrik evaluasi (`accuracy`, `f1_macro`) tiap model
- `POST /api/v1/predict` — Prediksi untuk 1 model terpilih
- `POST /api/v1/predict/compare` — Perbandingan prediksi di seluruh 4 model
