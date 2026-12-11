# Tutorial Lengkap: Pelatihan Model (Google Colab & VS Code) + Menjalankan Aplikasi Streamlit

Panduan ini menjelaskan cara melatih 4 model klasifikasi (**KNN**, **Decision Tree**, **Random Forest**, dan **XGBoost**) pada `pelatihan_model_ai_colab.ipynb` lalu menghubungkannya ke aplikasi web real-time `app.py`.

---

## Bagian A: Menjalankan Pelatihan Model di Google Colab

1. **Buka Google Colab**
   - Kunjungi [https://colab.research.google.com](https://colab.research.google.com).
   - Klik **File → Upload notebook**, lalu pilih file `pelatihan_model_ai_colab.ipynb`.
2. **Jalankan Cell 1 (Instalasi Library)**
   - Klik tombol ▶ (*Run*) pada cell `!pip install -q optuna xgboost scikit-learn joblib pandas matplotlib`.
   - Tunggu hingga tanda centang hijau muncul.
3. **Jalankan Cell 2 (Upload Dataset `steam.csv`)**
   - Notebook otomatis mendeteksi lingkungan Google Colab dan memunculkan tombol **Choose Files**.
   - Pilih file `steam.csv` dari komputer Anda.
4. **Jalankan Seluruh Cell Berikutnya Secara Berurutan**
   - Anda bisa klik **Runtime → Run all** (atau tekan `Ctrl + F9`).
   - Notebook akan menjalankan:
     - EDA & penyaringan game dengan `total_ulasan >= 50` (11.818 game)
     - Pelabelan 3 kelas (`Rendah` < 70%, `Sedang` 70%–<85%, `Tinggi` ≥ 85%)
     - Feature Engineering **56 fitur** (`price`, `required_age`, `achievements`, `english`, `release_year`, 26 genre, 3 platform, 22 kategori)
     - Pelatihan & tuning Optuna untuk **KNN**, **Decision Tree**, **Random Forest**, dan **XGBoost**
     - Penyimpanan otomatis ke `model_rating_steam.pkl`
5. **Unduh `model_rating_steam.pkl`**
   - Cell terakhir otomatis memicu unduhan `model_rating_steam.pkl` di Colab (atau buka panel folder di sebelah kiri Colab → klik kanan `model_rating_steam.pkl` → **Download**).
   - Letakkan file `model_rating_steam.pkl` tersebut di folder yang sama dengan `app.py`.

---

## Bagian B: Menjalankan Notebook & Aplikasi di VS Code (Lokal)

1. **Buka Folder Proyek di VS Code**
   - Buka VS Code → **File → Open Folder...** → pilih folder `pelatihan model ai`.
2. **Install Extension yang Dibutuhkan di VS Code**
   - **Python** (Microsoft)
   - **Jupyter** (Microsoft)
3. **Pilih Python Environment (`.venv`)**
   - Buka `pelatihan_model_ai_colab.ipynb`.
   - Di pojok kanan atas editor notebook, klik **Select Kernel** → **Python Environments** → pilih `.venv/bin/python` (atau `.venv\Scripts\python.exe` di Windows).
4. **Jalankan Cell Notebook**
   - Klik **Run All** di toolbar atas notebook.
   - Karena `steam.csv` sudah ada di folder yang sama, notebook langsung membacanya tanpa perlu upload manual.
   - Setelah selesai, `model_rating_steam.pkl` terbaru tersimpan di folder proyek.
5. **Jalankan Aplikasi Web Streamlit**
   - Buka Terminal di VS Code (`Ctrl + `` ` ``) lalu jalankan:
     ```bash
     .venv/bin/streamlit run app.py
     ```
     *(Di Windows PowerShell/CMD: `.venv\Scripts\streamlit run app.py`)*
   - Browser otomatis membuka `http://localhost:8501`.
   - Di aplikasi, Anda bisa mengubah 56 fitur secara **real-time**, berganti-ganti di antara 4 model (**Random Forest**, **XGBoost**, **KNN**, **Decision Tree**), menjalankan simulasi harga/fitur, serta melihat 8 game Steam pembanding.
