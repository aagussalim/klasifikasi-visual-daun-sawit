from __future__ import annotations

import os
from pathlib import Path

import gdown
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
MODEL_LOCAL = BASE_DIR / "models" / "model_final_untuk_demo.keras"
MODEL_CACHE_DIR = Path(os.getenv("MODEL_CACHE_DIR", "/tmp/sawit_model"))
MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
CLASS_NAMES = ["hijau_terbuka_visual", "pucat_kering_visual"]
DISPLAY_NAMES = {
    "hijau_terbuka_visual": "Hijau terbuka",
    "pucat_kering_visual": "Pucat / kering",
}

st.set_page_config(
    page_title="Klasifikasi Visual Daun Sawit",
    page_icon="🌴",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px;}
    [data-testid="stMetric"] {
        background: rgba(31, 111, 76, 0.08);
        border: 1px solid rgba(31, 111, 76, 0.18);
        padding: 14px 16px; border-radius: 14px;
    }
    .hero {
        padding: 1.2rem 1.4rem; border-radius: 18px;
        background: linear-gradient(120deg, rgba(24,92,62,.15), rgba(105,143,73,.08));
        border: 1px solid rgba(31,111,76,.18);
        margin-bottom: 1rem;
    }
    .small-note {color: #7b8580; font-size: .88rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

def get_drive_file_id() -> str:
    try:
        value = st.secrets.get("MODEL_GDRIVE_FILE_ID", "")
    except Exception:
        value = ""
    return str(value or os.getenv("MODEL_GDRIVE_FILE_ID", "")).strip()


def resolve_model_path() -> tuple[Path, str]:
    """Prioritaskan model di Google Drive; gunakan salinan lokal sebagai fallback."""
    file_id = get_drive_file_id()
    if file_id:
        target = MODEL_CACHE_DIR / f"model_{file_id}.keras"
        if not target.exists() or target.stat().st_size == 0:
            downloaded = gdown.download(
                id=file_id,
                output=str(target),
                quiet=False,
            )
            if not downloaded or not target.exists() or target.stat().st_size == 0:
                raise RuntimeError(
                    "Model tidak berhasil diunduh dari Google Drive. "
                    "Periksa File ID dan pastikan akses file disetel 'Anyone with the link'."
                )
        return target, "Google Drive"

    if MODEL_LOCAL.exists():
        return MODEL_LOCAL, "File model lokal di repository"

    raise FileNotFoundError(
        "Model belum ditemukan. Tambahkan MODEL_GDRIVE_FILE_ID pada Streamlit Secrets "
        "atau letakkan model_final_untuk_demo.keras di folder models/."
    )


@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def load_model_cached(model_path: str, file_size: int, modified_ns: int):
    model = tf.keras.models.load_model(
        model_path,
        compile=False,
        safe_mode=True,
    )
    input_shape = tuple(model.input_shape[1:])
    output_units = int(model.output_shape[-1])
    if input_shape != (224, 224, 3):
        raise ValueError(
            f"Ukuran input model {input_shape}, sedangkan aplikasi mengirim (224, 224, 3)."
        )
    if output_units != 2:
        raise ValueError(
            f"Model menghasilkan {output_units} output; aplikasi memerlukan 2 kelas."
        )
    return model


def prepare_image(image: Image.Image) -> np.ndarray:
    """
    RGB -> resize_with_pad 224x224 -> float32 0..255.
    Normalisasi ke [-1, 1] sudah tertanam sebagai layer Rescaling di dalam model.
    """
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    array = np.asarray(rgb, dtype=np.float32)
    tensor = tf.convert_to_tensor(array)
    tensor = tf.image.resize_with_pad(
        tensor,
        IMG_SIZE[0],
        IMG_SIZE[1],
        antialias=True,
    )
    return tf.expand_dims(tensor, axis=0).numpy()


def label_display(label: str) -> str:
    return DISPLAY_NAMES.get(label, label)


def load_csv(name: str) -> pd.DataFrame | None:
    path = BASE_DIR / "assets" / name
    if not path.exists():
        return None
    return pd.read_csv(path)


st.sidebar.title("🌴 Daun Sawit")
st.sidebar.caption("Sistem klasifikasi berbasis citra")
st.sidebar.markdown("---")
st.sidebar.markdown("**Model**  \nMobileNetV2 · 2 kelas")
st.sidebar.markdown("**Input**  \nRGB · 224 × 224 piksel")
st.sidebar.markdown("**Evaluasi**  \nStratified 4-Fold OOF")
st.sidebar.markdown("---")
st.sidebar.caption("Kategori merupakan label penampilan visual sementara.")

st.markdown(
    """
    <div class="hero">
      <h1 style="margin:0">Klasifikasi Visual Daun Kelapa Sawit</h1>
      <p style="margin:.5rem 0 0 0">
        Unggah foto daun atau pelepah sawit untuk memperoleh prediksi kategori visual
        menggunakan model MobileNetV2 yang sudah dilatih.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.warning(
    "Batasan penelitian: sistem membedakan tampilan visual "
    "'hijau terbuka' dan 'pucat/kering'. Hasil ini bukan pengukuran umur biologis "
    "pelepah, bukan diagnosis penyakit, dan bukan keputusan agronomis."
)

tab_predict, tab_eval, tab_info = st.tabs(
    ["Prediksi gambar", "Evaluasi model", "Informasi sistem"]
)

with tab_predict:
    left, right = st.columns([1.05, 0.95], gap="large")

    with left:
        uploaded = st.file_uploader(
            "Pilih gambar daun atau pelepah sawit",
            type=["jpg", "jpeg", "png", "webp"],
            help="Gunakan foto yang fokus, terang, dan menampilkan objek dengan jelas.",
        )
        if uploaded is not None:
            try:
                image = Image.open(uploaded)
                image = ImageOps.exif_transpose(image).convert("RGB")
                st.image(image, caption="Gambar yang diunggah", use_container_width=True)
            except Exception as exc:
                image = None
                st.error(f"Gambar tidak dapat dibaca: {exc}")
        else:
            image = None
            st.info("Unggah satu gambar untuk memulai prediksi.")

        run_prediction = st.button(
            "Prediksi gambar",
            type="primary",
            use_container_width=True,
            disabled=image is None,
        )

    with right:
        st.subheader("Hasil klasifikasi")
        if run_prediction and image is not None:
            try:
                model_path, model_source = resolve_model_path()
                stat = model_path.stat()
                model = load_model_cached(
                    str(model_path),
                    stat.st_size,
                    stat.st_mtime_ns,
                )
                batch = prepare_image(image)
                probabilities = np.asarray(model.predict(batch, verbose=0))[0]

                if probabilities.shape != (2,):
                    raise ValueError(
                        f"Output prediksi tidak sesuai: bentuk {probabilities.shape}."
                    )

                best_index = int(np.argmax(probabilities))
                best_label = CLASS_NAMES[best_index]
                best_score = float(probabilities[best_index])

                st.success(label_display(best_label))
                st.metric("Skor probabilitas tertinggi", f"{best_score * 100:.2f}%")
                st.caption(
                    "Skor probabilitas menunjukkan keluaran model untuk gambar ini, "
                    "bukan akurasi atau jaminan bahwa prediksi benar."
                )

                st.markdown("**Probabilitas setiap kelas**")
                for index, class_name in enumerate(CLASS_NAMES):
                    score = float(probabilities[index])
                    st.write(f"{label_display(class_name)} — {score * 100:.2f}%")
                    st.progress(float(np.clip(score, 0.0, 1.0)))

                st.caption(f"Model dimuat dari: {model_source}")
            except Exception as exc:
                st.error("Prediksi belum berhasil dijalankan.")
                st.exception(exc)
        else:
            st.markdown(
                """
                <div style="padding:1.2rem;border:1px dashed rgba(120,130,125,.5);
                            border-radius:14px;min-height:190px">
                  <b>Menunggu gambar</b>
                  <p class="small-note">
                    Hasil kelas, skor probabilitas, dan probabilitas kedua kategori
                    akan muncul di sini setelah tombol prediksi dijalankan.
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

with tab_eval:
    summary_df = load_csv("ringkasan_evaluasi_4fold.csv")
    fold_df = load_csv("fold_metrics.csv")
    report_df = load_csv("classification_report_oof.csv")
    oof_df = load_csv("prediksi_oof_18_foto.csv")

    if summary_df is not None and len(summary_df):
        s = summary_df.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("OOF accuracy", f"{float(s['oof_accuracy_persen']):.2f}%", "17 dari 18")
        m2.metric("Balanced accuracy", f"{float(s['oof_balanced_accuracy'])*100:.2f}%")
        m3.metric("Rata-rata validasi fold", f"{float(s['mean_validation_accuracy_sumber'])*100:.2f}%")
        m4.metric("Rata-rata training", f"{float(s['mean_train_accuracy_sumber'])*100:.2f}%")

        st.caption(
            "Evaluasi berasal dari 18 foto asli berlabel pada Stratified 4-Fold "
            "Out-of-Fold (OOF), dengan threshold tetap 0,50."
        )

    cm_path = BASE_DIR / "assets" / "confusion_matrix_oof.png"
    curve_path = BASE_DIR / "assets" / "kurva_akurasi_4fold.png"

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Confusion matrix OOF**")
        if cm_path.exists():
            st.image(str(cm_path), use_container_width=True)
    with c2:
        st.markdown("**Kurva akurasi training 4-fold**")
        if curve_path.exists():
            st.image(str(curve_path), use_container_width=True)

    if report_df is not None:
        st.markdown("**Classification report**")
        st.dataframe(report_df, use_container_width=True)

    if fold_df is not None:
        st.markdown("**Ringkasan per fold**")
        st.dataframe(fold_df, use_container_width=True)

    if oof_df is not None:
        st.markdown("**Prediksi Out-of-Fold per foto asli**")
        show = oof_df.copy()
        show["true_label"] = show["true_label"].map(label_display)
        show["predicted_label"] = show["predicted_label"].map(label_display)
        show["correct"] = show["correct"].map({True: "Benar", False: "Salah"})
        st.dataframe(show, use_container_width=True, hide_index=True)
        st.download_button(
            "Unduh tabel prediksi OOF (CSV)",
            data=oof_df.to_csv(index=False).encode("utf-8"),
            file_name="prediksi_oof_18_foto.csv",
            mime="text/csv",
        )

    st.info(
        "Angka OOF adalah hasil evaluasi cross-validation pada foto sumber yang "
        "ditahan bergantian, bukan hasil prediksi satu gambar dari website."
    )

with tab_info:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Dataset")
        st.write("Total inventaris: **100 gambar**")
        st.write("- 33 foto asli")
        st.write("- 67 gambar augmentasi")
        st.write("- 18 foto asli berlabel visual untuk evaluasi OOF")
        st.write("- 15 foto asli berstatus exclude")
        st.write("Supervised pool: **85 file**")
    with c2:
        st.markdown("### Model")
        st.write("**MobileNetV2** dengan transfer learning.")
        st.write("Input: RGB, 224 × 224 × 3.")
        st.write("Output: Softmax dua kelas.")
        st.write("File model: `model_final_untuk_demo.keras`.")
        st.write("Normalisasi `[-1, 1]` sudah berada di dalam model.")

    st.markdown("### Urutan preprocessing inferensi")
    st.code(
        "Gambar unggahan\n"
        "  → koreksi orientasi EXIF\n"
        "  → konversi RGB\n"
        "  → resize_with_pad 224 × 224\n"
        "  → float32 (rentang 0–255)\n"
        "  → model MobileNetV2\n"
        "  → Rescaling internal ke rentang [-1, 1]\n"
        "  → probabilitas dua kelas",
        language="text",
    )

    st.markdown("### Catatan interpretasi")
    st.write(
        "Label yang digunakan adalah kategori penampilan visual sementara. "
        "Kategori ini tidak boleh disebut sebagai umur atau tingkat kematangan "
        "biologis yang telah diverifikasi ahli."
    )

st.divider()
st.caption(
    "Prototipe akademik — Klasifikasi Visual Daun Kelapa Sawit · "
    "MobileNetV2 · Stratified 4-Fold Cross-Validation"
)
