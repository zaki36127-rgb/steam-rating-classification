import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_rating_steam.pkl"
DATA_PATH = BASE_DIR / "steam.csv"

CLASS_ORDER = ["Rendah", "Sedang", "Tinggi"]
CLASS_COLORS = {
    "Rendah": "#ef4444",
    "Sedang": "#f59e0b",
    "Tinggi": "#10b981",
}
CLASS_DESCRIPTIONS = {
    "Rendah": "Rasio ulasan positif < 70%",
    "Sedang": "Rasio ulasan positif 70% – < 85%",
    "Tinggi": "Rasio ulasan positif ≥ 85%",
}
CLASS_ICONS = {
    "Rendah": "🔴",
    "Sedang": "🟡",
    "Tinggi": "🟢",
}

DEV_PRESETS = {
    "Indie Single-Player": {
        "price": 7.99,
        "required_age": 0,
        "achievements": 25,
        "release_year": 2019,
        "english": True,
        "platforms": ["plat_windows", "plat_mac", "plat_linux"],
        "genres": ["genre_Indie", "genre_Adventure"],
        "categories": [
            "cat_Single-player",
            "cat_Steam Achievements",
            "cat_Steam Cloud",
            "cat_Full controller support",
        ],
    },
    "F2P Co-op / Multiplayer": {
        "price": 0.0,
        "required_age": 12,
        "achievements": 40,
        "release_year": 2019,
        "english": True,
        "platforms": ["plat_windows"],
        "genres": ["genre_Action", "genre_Free to Play", "genre_Massively Multiplayer"],
        "categories": [
            "cat_Multi-player",
            "cat_Online Multi-Player",
            "cat_Co-op",
            "cat_Online Co-op",
            "cat_In-App Purchases",
            "cat_Steam Achievements",
        ],
    },
    "AA Action RPG": {
        "price": 24.99,
        "required_age": 16,
        "achievements": 50,
        "release_year": 2018,
        "english": True,
        "platforms": ["plat_windows"],
        "genres": ["genre_Action", "genre_RPG", "genre_Adventure"],
        "categories": [
            "cat_Single-player",
            "cat_Steam Achievements",
            "cat_Full controller support",
            "cat_Steam Cloud",
            "cat_Steam Trading Cards",
        ],
    },
    "VR Showcase": {
        "price": 14.99,
        "required_age": 0,
        "achievements": 15,
        "release_year": 2018,
        "english": True,
        "platforms": ["plat_windows"],
        "genres": ["genre_Action", "genre_Indie", "genre_Simulation"],
        "categories": [
            "cat_Single-player",
            "cat_VR Support",
            "cat_Steam Achievements",
            "cat_Stats",
        ],
    },
}


@st.cache_resource
def load_bundle(path: Path) -> dict:
    """Memuat model pipeline dan daftar 56 fitur."""
    return joblib.load(path)


@st.cache_data
def load_reference_games(data_path: Path, fitur: tuple[str, ...]) -> dict | None:
    """Merekonstruksi dataset referensi & X_train persis seperti notebook untuk explorer."""
    if not data_path.exists():
        return None

    df = pd.read_csv(data_path)
    df["total_ulasan"] = df["positive_ratings"] + df["negative_ratings"]
    data = df[df["total_ulasan"] >= 50].copy()
    data["rasio_positif"] = data["positive_ratings"] / data["total_ulasan"]
    data["release_year"] = pd.to_datetime(data["release_date"], errors="coerce").dt.year
    data["label"] = data["rasio_positif"].apply(
        lambda r: "Rendah" if r < 0.70 else ("Sedang" if r < 0.85 else "Tinggi")
    )

    genres = data["genres"].str.get_dummies(sep=";").add_prefix("genre_")
    platforms = data["platforms"].str.get_dummies(sep=";").add_prefix("plat_")
    cats = data["categories"].str.get_dummies(sep=";").add_prefix("cat_")
    cats = cats.loc[:, cats.sum() >= 100]
    angka = data[["price", "required_age", "achievements", "english", "release_year"]]
    X = pd.concat([angka, genres, platforms, cats], axis=1).fillna(0)
    X = X.reindex(columns=list(fitur), fill_value=0)
    y = data["label"]

    X_train, _, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    meta_cols = [
        "appid",
        "name",
        "developer",
        "release_year",
        "price",
        "required_age",
        "achievements",
        "english",
        "total_ulasan",
        "rasio_positif",
        "label",
    ]
    meta_all = data[meta_cols].copy()
    meta_train = meta_all.loc[X_train.index].reset_index(drop=True)

    neighbor_scaler = StandardScaler()
    x_train_scaled = neighbor_scaler.fit_transform(X_train)
    neighbor_index = NearestNeighbors(n_neighbors=8, metric="manhattan")
    neighbor_index.fit(x_train_scaled)

    return {
        "X_all": X.reset_index(drop=True),
        "meta_all": meta_all.reset_index(drop=True),
        "meta_train": meta_train,
        "neighbor_scaler": neighbor_scaler,
        "neighbor_index": neighbor_index,
    }


def get_model_classes(model, label_classes: list[str] | None = None) -> list[str]:
    """Mengembalikan nama kelas string, termasuk mapping label integer dari XGBoost."""
    raw = list(model.classes_)
    if all(isinstance(c, (int, np.integer)) for c in raw) and label_classes:
        return [str(label_classes[int(c)]) for c in raw]
    return [str(c) for c in raw]


def strip_prefix(col: str, prefix: str) -> str:
    return col[len(prefix):] if col.startswith(prefix) else col


def format_feature_name(col: str) -> str:
    if col.startswith("genre_"):
        return f"Genre: {strip_prefix(col, 'genre_')}"
    if col.startswith("plat_"):
        return f"Platform: {strip_prefix(col, 'plat_').capitalize()}"
    if col.startswith("cat_"):
        return f"Kategori: {strip_prefix(col, 'cat_')}"
    labels = {
        "price": "Harga (£)",
        "required_age": "Usia Minimum",
        "achievements": "Jumlah Achievements",
        "english": "Bahasa Inggris",
        "release_year": "Tahun Rilis",
    }
    return labels.get(col, col)


def init_widget_state(fitur: list[str], plat_cols: list[str]) -> None:
    """Inisialisasi state default widget agar perubahan selalu reaktif real-time."""
    if "w_initialized" in st.session_state:
        return

    default = DEV_PRESETS["Indie Single-Player"]
    genre_set = set(c for c in fitur if c.startswith("genre_"))
    cat_set = set(c for c in fitur if c.startswith("cat_"))

    st.session_state["w_price"] = float(default["price"])
    st.session_state["w_required_age"] = int(default["required_age"])
    st.session_state["w_achievements"] = int(default["achievements"])
    st.session_state["w_release_year"] = int(default["release_year"])
    st.session_state["w_english"] = bool(default["english"])
    for p in plat_cols:
        st.session_state[f"w_{p}"] = p in default["platforms"]
    st.session_state["w_genres"] = [g for g in default["genres"] if g in genre_set]
    st.session_state["w_categories"] = [c for c in default["categories"] if c in cat_set]
    st.session_state["loaded_game_info"] = None
    st.session_state["w_initialized"] = True


def apply_preset_callback(preset_name: str, fitur: list[str], plat_cols: list[str]) -> None:
    preset = DEV_PRESETS[preset_name]
    genre_set = set(c for c in fitur if c.startswith("genre_"))
    cat_set = set(c for c in fitur if c.startswith("cat_"))

    st.session_state["w_price"] = float(preset["price"])
    st.session_state["w_required_age"] = int(preset["required_age"])
    st.session_state["w_achievements"] = int(preset["achievements"])
    st.session_state["w_release_year"] = int(preset["release_year"])
    st.session_state["w_english"] = bool(preset["english"])
    for p in plat_cols:
        st.session_state[f"w_{p}"] = p in preset["platforms"]
    st.session_state["w_genres"] = [g for g in preset["genres"] if g in genre_set]
    st.session_state["w_categories"] = [c for c in preset["categories"] if c in cat_set]
    st.session_state["loaded_game_info"] = None


def apply_steam_game_callback(
    row_x: pd.Series,
    meta_row: pd.Series,
    genre_cols: list[str],
    plat_cols: list[str],
    cat_cols: list[str],
) -> None:
    st.session_state["w_price"] = float(min(max(row_x["price"], 0.0), 100.0))
    st.session_state["w_required_age"] = int(min(max(row_x["required_age"], 0), 18))
    st.session_state["w_achievements"] = int(min(max(row_x["achievements"], 0), 500))
    st.session_state["w_release_year"] = int(min(max(row_x["release_year"], 1997), 2030))
    st.session_state["w_english"] = bool(row_x["english"] == 1)
    for p in plat_cols:
        st.session_state[f"w_{p}"] = bool(row_x[p] == 1)
    st.session_state["w_genres"] = [g for g in genre_cols if row_x[g] == 1]
    st.session_state["w_categories"] = [c for c in cat_cols if row_x[c] == 1]
    st.session_state["loaded_game_info"] = {
        "name": str(meta_row["name"]),
        "label": str(meta_row["label"]),
        "rasio_positif": float(meta_row["rasio_positif"]),
        "total_ulasan": int(meta_row["total_ulasan"]),
    }


def build_current_vector(
    fitur: list[str],
    plat_cols: list[str],
) -> pd.DataFrame:
    """Membaca seluruh state widget aktif dan menyusun DataFrame 1x56."""
    row = {col: 0 for col in fitur}
    row["price"] = float(st.session_state["w_price"])
    row["required_age"] = int(st.session_state["w_required_age"])
    row["achievements"] = int(st.session_state["w_achievements"])
    row["english"] = 1 if st.session_state["w_english"] else 0
    row["release_year"] = int(st.session_state["w_release_year"])

    for p in plat_cols:
        if st.session_state.get(f"w_{p}", False):
            row[p] = 1
    for g in st.session_state.get("w_genres", []):
        if g in row:
            row[g] = 1
    for c in st.session_state.get("w_categories", []):
        if c in row:
            row[c] = 1

    return pd.DataFrame([row], columns=fitur)


def compute_feature_sensitivity(
    model,
    input_df: pd.DataFrame,
    binary_cols: list[str],
    base_probs: dict[str, float],
    label_classes: list[str] | None = None,
) -> pd.DataFrame:
    """Simulasi batch real-time untuk mengukur dampak toggle setiap fitur biner."""
    classes = get_model_classes(model, label_classes)
    idx_tinggi = classes.index("Tinggi")
    idx_rendah = classes.index("Rendah")

    base_row = input_df.iloc[0]
    batch_rows = []
    meta = []

    for col in binary_cols:
        cur_val = int(base_row[col])
        new_val = 1 - cur_val
        modified = base_row.copy()
        modified[col] = new_val
        batch_rows.append(modified)
        meta.append((col, cur_val, new_val))

    batch_df = pd.DataFrame(batch_rows, columns=input_df.columns)
    probs = model.predict_proba(batch_df)

    records = []
    for (col, cur_val, new_val), p_vec in zip(meta, probs):
        delta_tinggi = (float(p_vec[idx_tinggi]) - base_probs["Tinggi"]) * 100.0
        delta_rendah = (float(p_vec[idx_rendah]) - base_probs["Rendah"]) * 100.0
        records.append(
            {
                "kolom": col,
                "fitur": format_feature_name(col),
                "aksi": "Tambahkan" if new_val == 1 else "Hapus",
                "status_saat_ini": "Aktif" if cur_val == 1 else "Nonaktif",
                "delta_tinggi": delta_tinggi,
                "delta_rendah": delta_rendah,
                "peluang_tinggi_baru": float(p_vec[idx_tinggi]) * 100.0,
            }
        )
    return pd.DataFrame(records)


def compute_numeric_sweep(
    model,
    input_df: pd.DataFrame,
    col_name: str,
    values: list[float | int],
    label_classes: list[str] | None = None,
) -> pd.DataFrame:
    """Simulasi batch kurva probabilitas terhadap perubahan 1 fitur numerik."""
    classes = get_model_classes(model, label_classes)
    base_row = input_df.iloc[0]
    rows = []
    for v in values:
        r = base_row.copy()
        r[col_name] = v
        rows.append(r)

    batch_df = pd.DataFrame(rows, columns=input_df.columns)
    probs = model.predict_proba(batch_df)

    records = []
    for val, p_vec in zip(values, probs):
        for cls_name, p in zip(classes, p_vec):
            records.append(
                {
                    col_name: val,
                    "Kelas": cls_name,
                    "Probabilitas (%)": float(p) * 100.0,
                }
            )
    return pd.DataFrame(records)


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .hero-card {
            border-radius: 14px;
            padding: 1.15rem 1.35rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
            background: rgba(15, 23, 42, 0.03);
            margin-bottom: 0.75rem;
        }
        .hero-badge {
            display: inline-block;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            margin-bottom: 0.4rem;
        }
        .hero-title {
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0.15rem 0 0.25rem 0;
        }
        .hero-sub {
            font-size: 0.92rem;
            opacity: 0.82;
            margin: 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Steam Dev Rating Studio — Real-Time",
        page_icon="🎮",
        layout="wide",
    )
    inject_styles()

    if not MODEL_PATH.exists():
        st.error(f"File model tidak ditemukan di `{MODEL_PATH}`.")
        st.stop()

    bundle = load_bundle(MODEL_PATH)
    fitur: list[str] = list(bundle["fitur"])
    label_classes: list[str] | None = bundle.get("label_classes")
    all_models: dict = bundle.get("models") or {"Model Utama": bundle["model"]}
    model_metrics: dict = bundle.get("metrics", {})

    genre_cols = [c for c in fitur if c.startswith("genre_")]
    plat_cols = [c for c in fitur if c.startswith("plat_")]
    cat_cols = [c for c in fitur if c.startswith("cat_")]
    binary_cols = ["english"] + plat_cols + genre_cols + cat_cols

    init_widget_state(fitur, plat_cols)
    ref_data = load_reference_games(DATA_PATH, tuple(fitur))

    # Header
    h_left, h_right = st.columns([2.4, 1.3])
    with h_left:
        st.title("🎮 Steam Dev Rating Studio")
        st.caption(
            "Simulasi & klasifikasi kelas rating game Steam **secara real-time** "
            "(tanpa tombol submit) berdasarkan 56 fitur untuk membantu keputusan desain & rilis developer."
        )
    with h_right:
        selected_model_name = st.selectbox(
            "Model Klasifikasi Aktif",
            options=list(all_models.keys()),
            key="w_model_name",
        )
        model = all_models[selected_model_name]
        m_info = model_metrics.get(selected_model_name)
        if m_info:
            st.caption(
                f"⚡ Real-Time • Akurasi uji: **{m_info['accuracy']*100:.1f}%** • "
                f"F1-macro: **{m_info['f1_macro']:.3f}**"
            )
        else:
            st.caption(f"⚡ Real-Time • Model: `{type(model).__name__}`")

        if model_metrics:
            with st.expander("📊 Perbandingan 4 Model (Optuna)", expanded=False):
                comp_rows = [
                    {
                        "Model": name,
                        "Akurasi (%)": round(vals["accuracy"] * 100, 2),
                        "F1-Macro": round(vals["f1_macro"], 4),
                    }
                    for name, vals in model_metrics.items()
                ]
                st.dataframe(
                    pd.DataFrame(comp_rows).sort_values("F1-Macro", ascending=False),
                    width="stretch",
                    hide_index=True,
                )

    # Quick Presets + Real Steam Game Loader
    with st.expander("🚀 Preset Developer & Template Game Nyata Steam", expanded=False):
        st.caption("Pilih arketipe cepat atau muat konfigurasi dari game nyata di dataset Steam:")
        p_cols = st.columns(len(DEV_PRESETS))
        for idx, preset_name in enumerate(DEV_PRESETS):
            p_cols[idx].button(
                preset_name,
                key=f"btn_preset_{preset_name}",
                width="stretch",
                on_click=apply_preset_callback,
                args=(preset_name, fitur, plat_cols),
            )

        if ref_data is not None:
            meta_all = ref_data["meta_all"]
            X_all = ref_data["X_all"]
            top_sorted = meta_all.sort_values("total_ulasan", ascending=False)
            options_idx = top_sorted.index.tolist()

            sel_col, btn_col = st.columns([4, 1])
            with sel_col:
                chosen_idx = st.selectbox(
                    "Pilih game nyata dari Steam (diurutkan berdasarkan jumlah ulasan):",
                    options=options_idx,
                    format_func=lambda i: (
                        f"{meta_all.loc[i, 'name']} "
                        f"({int(meta_all.loc[i, 'release_year'])}, £{meta_all.loc[i, 'price']:.2f}) — "
                        f"Aktual: {meta_all.loc[i, 'label']} ({meta_all.loc[i, 'rasio_positif']*100:.1f}%)"
                    ),
                    key="steam_game_selector",
                )
            with btn_col:
                st.markdown("<div style='height: 1.7rem'></div>", unsafe_allow_html=True)
                st.button(
                    "Muat Game Ini",
                    type="primary",
                    width="stretch",
                    on_click=apply_steam_game_callback,
                    args=(
                        X_all.loc[chosen_idx],
                        meta_all.loc[chosen_idx],
                        genre_cols,
                        plat_cols,
                        cat_cols,
                    ),
                )

    # Main 2-column real-time workspace
    col_inputs, col_live = st.columns([1.15, 1.0], gap="large")

    with col_inputs:
        st.subheader("🎛️ Konfigurasi 56 Fitur Game")

        tab_basic, tab_genre, tab_cat = st.tabs(
            [
                "Harga, Rilis & Platform (9)",
                f"Genre ({len(genre_cols)})",
                f"Kategori Steam ({len(cat_cols)})",
            ]
        )

        with tab_basic:
            c1, c2 = st.columns(2)
            with c1:
                st.slider(
                    "Harga Game (£ GBP)",
                    min_value=0.0,
                    max_value=100.0,
                    step=0.50,
                    key="w_price",
                    help="0.0 untuk Free to Play. Dataset Steam memakai harga dalam GBP.",
                )
                st.slider(
                    "Jumlah Achievements",
                    min_value=0,
                    max_value=500,
                    step=1,
                    key="w_achievements",
                )
            with c2:
                st.slider(
                    "Tahun Rilis",
                    min_value=1997,
                    max_value=2030,
                    step=1,
                    key="w_release_year",
                )
                st.select_slider(
                    "Batas Usia Minimum (required_age)",
                    options=[0, 3, 7, 12, 16, 18],
                    key="w_required_age",
                )

            st.markdown("**Bahasa & Dukungan Platform**")
            chk_cols = st.columns(1 + len(plat_cols))
            with chk_cols[0]:
                st.toggle("Bahasa Inggris", key="w_english")
            for idx, p in enumerate(plat_cols):
                with chk_cols[idx + 1]:
                    st.toggle(
                        strip_prefix(p, "plat_").capitalize(),
                        key=f"w_{p}",
                    )

        with tab_genre:
            st.multiselect(
                "Pilih Genre Game:",
                options=genre_cols,
                key="w_genres",
                format_func=lambda c: strip_prefix(c, "genre_"),
                placeholder="Pilih satu atau lebih genre...",
            )
            st.caption(
                f"Terpilih: **{len(st.session_state['w_genres'])}** dari {len(genre_cols)} genre."
            )

        with tab_cat:
            st.multiselect(
                "Pilih Fitur / Kategori Steam:",
                options=cat_cols,
                key="w_categories",
                format_func=lambda c: strip_prefix(c, "cat_"),
                placeholder="Pilih fitur Steam (Single-player, Cloud, Co-op, dll.)...",
            )
            st.caption(
                f"Terpilih: **{len(st.session_state['w_categories'])}** dari {len(cat_cols)} kategori."
            )

    # Real-time inference
    input_df = build_current_vector(fitur, plat_cols)
    classes = get_model_classes(model, label_classes)
    proba_arr = model.predict_proba(input_df)[0]
    proba_map = {cls: float(p) for cls, p in zip(classes, proba_arr)}
    raw_pred = model.predict(input_df)[0]
    if isinstance(raw_pred, (int, np.integer)) and label_classes:
        pred_label = str(label_classes[int(raw_pred)])
    else:
        pred_label = str(raw_pred)

    with col_live:
        st.subheader("📡 Prediksi Real-Time")
        color_hex = CLASS_COLORS.get(pred_label, "#3b82f6")
        icon = CLASS_ICONS.get(pred_label, "🎯")
        pred_pct = proba_map[pred_label] * 100.0
        sorted_probs = sorted(proba_map.values(), reverse=True)
        margin_pct = (sorted_probs[0] - sorted_probs[1]) * 100.0

        st.markdown(
            f"""
            <div class="hero-card" style="border-left: 6px solid {color_hex};">
                <span class="hero-badge" style="background: {color_hex}22; color: {color_hex};">
                    {icon} Prediksi Kelas Rating
                </span>
                <div class="hero-title" style="color: {color_hex};">{pred_label} ({pred_pct:.1f}%)</div>
                <p class="hero-sub">
                    {CLASS_DESCRIPTIONS.get(pred_label, '')} • Selisih keyakinan terhadap kelas kedua: <b>+{margin_pct:.1f}%</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        loaded_info = st.session_state.get("loaded_game_info")
        if loaded_info:
            match_text = "Sesuai" if loaded_info["label"] == pred_label else "Berbeda"
            st.caption(
                f"📌 Baseline game: **{loaded_info['name']}** — Rating aktual: "
                f"**{loaded_info['label']}** ({loaded_info['rasio_positif']*100:.1f}% dari {loaded_info['total_ulasan']:,} ulasan) · Status model: **{match_text}**"
            )

        m_cols = st.columns(len(CLASS_ORDER))
        for idx, cls_name in enumerate(CLASS_ORDER):
            m_cols[idx].metric(
                label=f"{CLASS_ICONS[cls_name]} {cls_name}",
                value=f"{proba_map.get(cls_name, 0.0) * 100:.1f}%",
            )

        prob_df = pd.DataFrame(
            {
                "Kelas": CLASS_ORDER,
                "Probabilitas (%)": [proba_map.get(c, 0.0) * 100.0 for c in CLASS_ORDER],
            }
        )
        prob_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=6)
            .encode(
                x=alt.X("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100])),
                y=alt.Y("Kelas:N", sort=CLASS_ORDER, title=None),
                color=alt.Color(
                    "Kelas:N",
                    scale=alt.Scale(
                        domain=CLASS_ORDER,
                        range=[CLASS_COLORS[c] for c in CLASS_ORDER],
                    ),
                    legend=None,
                ),
                tooltip=["Kelas", alt.Tooltip("Probabilitas (%):Q", format=".1f")],
            )
            .properties(height=145)
        )
        st.altair_chart(prob_chart, width="stretch")

    # Developer Real-Time Analytics Section
    st.divider()
    st.subheader("🧪 Lab Analisis Developer (Real-Time What-If)")

    tab_impact, tab_curves, tab_neighbors, tab_inspect = st.tabs(
        [
            "💡 Dampak & Rekomendasi Fitur",
            "📈 Simulasi Harga & Achievements",
            "🧭 Game Steam Serupa",
            "🧾 Vektor 56 Fitur & Export",
        ]
    )

    with tab_impact:
        st.caption(
            "Menguji perubahan 1 fitur pada konfigurasi Anda saat ini secara paralel untuk melihat "
            "fitur mana yang paling menaikkan atau menurunkan peluang kelas **Tinggi**."
        )
        sens_df = compute_feature_sensitivity(
            model, input_df, binary_cols, proba_map, label_classes
        )

        add_df = (
            sens_df[sens_df["aksi"] == "Tambahkan"]
            .sort_values("delta_tinggi", ascending=False)
        )
        rem_df = (
            sens_df[sens_df["aksi"] == "Hapus"]
            .sort_values("delta_tinggi", ascending=False)
        )

        c_add, c_rem = st.columns(2)
        with c_add:
            st.markdown("#### Jika Fitur Ditambahkan")
            top_add = pd.concat([add_df.head(7), add_df.tail(5)]).drop_duplicates("kolom")
            chart_add = (
                alt.Chart(top_add)
                .mark_bar(cornerRadius=4)
                .encode(
                    x=alt.X("delta_tinggi:Q", title="Perubahan Peluang Tinggi (%)"),
                    y=alt.Y("fitur:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.delta_tinggi >= 0,
                        alt.value("#10b981"),
                        alt.value("#ef4444"),
                    ),
                    tooltip=[
                        "fitur",
                        alt.Tooltip("delta_tinggi:Q", title="Delta Tinggi (%)", format="+.2f"),
                        alt.Tooltip("peluang_tinggi_baru:Q", title="Peluang Tinggi Baru (%)", format=".1f"),
                    ],
                )
                .properties(height=300)
            )
            st.altair_chart(chart_add, width="stretch")

        with c_rem:
            st.markdown("#### Jika Fitur Aktif Saat Ini Dihapus")
            if rem_df.empty:
                st.info("Belum ada fitur biner yang aktif.")
            else:
                chart_rem = (
                    alt.Chart(rem_df)
                    .mark_bar(cornerRadius=4)
                    .encode(
                        x=alt.X("delta_tinggi:Q", title="Perubahan Peluang Tinggi (%)"),
                        y=alt.Y("fitur:N", sort="-x", title=None),
                        color=alt.condition(
                            alt.datum.delta_tinggi >= 0,
                            alt.value("#10b981"),
                            alt.value("#ef4444"),
                        ),
                        tooltip=[
                            "fitur",
                            alt.Tooltip("delta_tinggi:Q", title="Delta Tinggi (%)", format="+.2f"),
                            alt.Tooltip("peluang_tinggi_baru:Q", title="Peluang Tinggi Baru (%)", format=".1f"),
                        ],
                    )
                    .properties(height=max(160, min(320, 28 * len(rem_df))))
                )
                st.altair_chart(chart_rem, width="stretch")

    with tab_curves:
        st.caption(
            "Menunjukkan bagaimana probabilitas rating berubah jika Anda mengubah **Harga** atau "
            "**Achievements** sambil menjaga 55 fitur lainnya tetap sama. Garis putus-putus menandai posisi Anda saat ini."
        )
        cur_price = float(st.session_state["w_price"])
        cur_ach = int(st.session_state["w_achievements"])

        price_grid = sorted(set([float(x) for x in range(0, 62, 2)] + [cur_price]))
        ach_grid = sorted(set(list(range(0, 210, 10)) + [cur_ach]))

        price_sweep = compute_numeric_sweep(
            model, input_df, "price", price_grid, label_classes
        )
        ach_sweep = compute_numeric_sweep(
            model, input_df, "achievements", ach_grid, label_classes
        )

        col_p, col_a = st.columns(2)
        with col_p:
            st.markdown("#### Sensitivitas Harga (£)")
            base_p = (
                alt.Chart(price_sweep)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("price:Q", title="Harga (£)"),
                    y=alt.Y("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Kelas:N",
                        scale=alt.Scale(
                            domain=CLASS_ORDER,
                            range=[CLASS_COLORS[c] for c in CLASS_ORDER],
                        ),
                    ),
                    tooltip=["price", "Kelas", alt.Tooltip("Probabilitas (%):Q", format=".1f")],
                )
            )
            rule_p = (
                alt.Chart(pd.DataFrame({"price": [cur_price]}))
                .mark_rule(strokeDash=[5, 5], strokeWidth=2, color="#64748b")
                .encode(x="price:Q")
            )
            st.altair_chart((base_p + rule_p).properties(height=300), width="stretch")

        with col_a:
            st.markdown("#### Sensitivitas Achievements")
            base_a = (
                alt.Chart(ach_sweep)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("achievements:Q", title="Jumlah Achievements"),
                    y=alt.Y("Probabilitas (%):Q", scale=alt.Scale(domain=[0, 100])),
                    color=alt.Color(
                        "Kelas:N",
                        scale=alt.Scale(
                            domain=CLASS_ORDER,
                            range=[CLASS_COLORS[c] for c in CLASS_ORDER],
                        ),
                    ),
                    tooltip=["achievements", "Kelas", alt.Tooltip("Probabilitas (%):Q", format=".1f")],
                )
            )
            rule_a = (
                alt.Chart(pd.DataFrame({"achievements": [cur_ach]}))
                .mark_rule(strokeDash=[5, 5], strokeWidth=2, color="#64748b")
                .encode(x="achievements:Q")
            )
            st.altair_chart((base_a + rule_a).properties(height=300), width="stretch")

    with tab_neighbors:
        if ref_data is None:
            st.info("Dataset `steam.csv` tidak tersedia untuk menampilkan game serupa.")
        else:
            scaler = ref_data["neighbor_scaler"]
            neighbor_index = ref_data["neighbor_index"]
            meta_train = ref_data["meta_train"]

            x_scaled = scaler.transform(input_df)
            dists, idxs = neighbor_index.kneighbors(x_scaled, n_neighbors=8)
            neighbors = meta_train.iloc[idxs[0]].copy()
            neighbors.insert(0, "Jarak Fitur", np.round(dists[0], 3))
            neighbors["Rasio Positif (%)"] = (neighbors["rasio_positif"] * 100.0).round(1)

            counts = neighbors["label"].value_counts()
            st.caption(
                "8 game terdekat dari data latih (jarak Manhattan terstandarisasi) sebagai pembanding pasar "
                f"(🟢 Tinggi: **{counts.get('Tinggi', 0)}**, 🟡 Sedang: **{counts.get('Sedang', 0)}**, 🔴 Rendah: **{counts.get('Rendah', 0)}**)."
            )
            show_cols = [
                "name",
                "developer",
                "release_year",
                "price",
                "Rasio Positif (%)",
                "total_ulasan",
                "label",
                "Jarak Fitur",
            ]
            st.dataframe(
                neighbors[show_cols].rename(
                    columns={
                        "name": "Judul Game",
                        "developer": "Developer",
                        "release_year": "Tahun",
                        "price": "Harga (£)",
                        "total_ulasan": "Total Ulasan",
                        "label": "Kelas Aktual",
                    }
                ),
                width="stretch",
                hide_index=True,
            )

    with tab_inspect:
        only_active = st.checkbox("Tampilkan hanya fitur aktif (nilai ≠ 0)", value=True)
        vec_series = input_df.iloc[0]
        inspect_df = pd.DataFrame(
            {
                "Nama Kolom (Model)": vec_series.index,
                "Label": [format_feature_name(c) for c in vec_series.index],
                "Nilai": vec_series.values,
            }
        )
        if only_active:
            inspect_df = inspect_df[inspect_df["Nilai"] != 0]

        st.dataframe(inspect_df, width="stretch", hide_index=True)

        export_payload = {
            "prediksi_kelas": pred_label,
            "probabilitas": {k: round(v, 4) for k, v in proba_map.items()},
            "fitur_56": {col: float(val) if col == "price" else int(val) for col, val in vec_series.items()},
        }
        st.download_button(
            "⬇️ Unduh Konfigurasi & Hasil Prediksi (JSON)",
            data=json.dumps(export_payload, indent=2),
            file_name="prediksi_rating_steam.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
