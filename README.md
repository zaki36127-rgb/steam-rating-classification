# Cari Game Steam (Steam Game Rating Predictor)

Aplikasi mobile Android berbasis Flutter (arsitektur **MVVM**) yang terhubung ke backend **FastAPI** untuk memprediksi kelas rating game Steam (`Rendah`, `Sedang`, `Tinggi`) dari 56 fitur metadata toko Steam menggunakan bundle model `model_rating_steam.pkl` (`Random Forest (Optuna)`, `XGBoost (Optuna)`, `KNN (Optuna)`, dan `Decision Tree (Optuna)`).

## Diagram Arsitektur MVVM + Backend

```mermaid
flowchart LR
    View["Views (UI Only)\nPredictPage / ComparePage / HistoryPage / AboutPage"]
    VM["ViewModels (ChangeNotifier)\nPredictViewModel / CompareViewModel / HistoryViewModel / SettingsViewModel"]
    Repo["Repository Interfaces & Impl\nPredictionRepository / HistoryRepository / SettingsRepository"]
    Svc["Services\nApiService (HTTP 10s) & LocalStorageService"]
    API["FastAPI Backend\nbackend/main.py"]
    Model["ML Bundle\nmodel_rating_steam.pkl"]

    View -->|"watch / read & action calls"| VM
    VM -->|"Result<T>"| Repo
    Repo --> Svc
    Svc -->|"JSON over HTTP"| API
    API -->|"joblib 56-feature vector"| Model
```

## Penerapan MVVM

1. **View (`lib/presentation/views/`, `lib/presentation/widgets/`)**:
   Hanya berisi widget UI. Tidak ada panggilan HTTP atau logika bisnis di dalam View. View membaca state melalui `context.watch<T>()` / `Consumer<T>` dan memicu aksi melalui method ViewModel.
2. **ViewModel (`lib/presentation/viewmodels/`)**:
   Meng-extend `ChangeNotifier` (hanya mengimpor `package:flutter/foundation.dart`, tanpa `BuildContext` atau widget Flutter). Mengekspos state berbasis enum `UiState` (`idle`, `loading`, `success`, `error`) dan bergantung hanya pada **interface Repository**.
3. **Repository (`lib/data/repositories/`)**:
   Abstraksi `PredictionRepository`, `HistoryRepository`, dan `SettingsRepository`. Memetakan respons dan exception dari `ApiService` / `LocalStorageService` menjadi tipe `Result<T>` (`Success<T>` / `Failure<T>`) dengan error terstruktur (`NetworkError`, `TimeoutError`, `ServerError`, `ValidationError`) berbahasa Indonesia.
4. **Data / Service & Model (`lib/data/services/`, `lib/data/models/`)**:
   Model data immutable (`FeatureSchema`, `PredictionRequest`, `PredictionResult`, `ModelMetrics`, `ModelInfo`, `HistoryEntry`) lengkap dengan `fromJson`/`toJson` dan equality (`==`/`hashCode`). `ApiService` menangani komunikasi HTTP (timeout 10 detik) dan `LocalStorageService` menyimpan riwayat serta pengaturan di `SharedPreferences`.
5. **Dependency Injection (`lib/app.dart`)**:
   Seluruh repository dan ViewModel di-inject melalui `MultiProvider`, sehingga ViewModel mudah diuji secara terisolasi dengan fake repository.

## Struktur Folder

```text
.
├── android/                        # Konfigurasi Android (minSdk 21, targetSdk 33, INTERNET, cleartext)
├── backend/                        # Layanan REST API FastAPI
│   ├── __init__.py
│   ├── main.py                     # Startup load joblib, validasi Pydantic, CORS, endpoints v1
│   ├── requirements.txt            # Dependensi Python backend
│   └── README.md
├── lib/
│   ├── main.dart                   # Entry point & inisialisasi SharedPreferences/DI
│   ├── app.dart                    # MaterialApp, tema light/dark, rute, MultiProvider
│   ├── core/
│   │   ├── config/api_config.dart  # API_BASE_URL dari --dart-define (default 10.0.2.2:8000)
│   │   ├── constants/app_colors.dart
│   │   ├── theme/app_theme.dart    # Material 3 light & dark theme
│   │   └── utils/result.dart       # sealed Result<T> & AppError
│   ├── data/
│   │   ├── models/                 # FeatureSchema, ModelInfo, ModelMetrics, PredictionRequest, PredictionResult, HistoryEntry
│   │   ├── repositories/           # Interface + implementasi Prediction, History, Settings
│   │   └── services/               # ApiService & LocalStorageService
│   └── presentation/
│       ├── viewmodels/             # PredictViewModel, CompareViewModel, HistoryViewModel, SettingsViewModel
│       ├── views/                  # HomePage, PredictPage, ComparePage, HistoryPage, AboutPage, SettingsSheet
│       └── widgets/                # ProbabilityBar, ClassBadge, GenreChipSelector, LoadingOverlay, ErrorBanner
├── test/                           # Unit test model, ViewModel (fake repo), & widget test PredictPage
├── model_rating_steam.pkl          # Bundle model scikit-learn / XGBoost (56 fitur)
└── pubspec.yaml
```

## Cara Menjalankan

### 1. Jalankan Backend FastAPI

Pastikan file `model_rating_steam.pkl` berada di root folder proyek.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

*(Alternatif jika dijalankan dari dalam folder `backend/`: `uvicorn main:app --host 0.0.0.0 --port 8000 --reload`.)*

Verifikasi server berjalan:

```bash
curl http://127.0.0.1:8000/health
```

### 2. Jalankan Aplikasi Flutter di Emulator Android

Emulator Android mengakses `localhost` komputer host melalui `10.0.2.2`:

```bash
flutter pub get
flutter run -d emulator-5554 --dart-define=API_BASE_URL=http://10.0.2.2:8000
```

### 3. Analisis Statis & Pengujian

```bash
flutter analyze
flutter test
```

## Build APK Release (Android)

Untuk membangun APK release yang siap dipasang di perangkat/emulator Android:

```bash
flutter build apk --release --dart-define=API_BASE_URL=http://10.0.2.2:8000
```

Hasil build APK akan tersimpan di `build/app/outputs/flutter-apk/app-release.apk`.

> **Catatan untuk perangkat fisik:** Ganti `10.0.2.2` dengan IP LAN komputer host Anda (mis. `http://192.168.1.10:8000`) lewat `--dart-define` atau menu **Pengaturan** di kanan atas aplikasi.
