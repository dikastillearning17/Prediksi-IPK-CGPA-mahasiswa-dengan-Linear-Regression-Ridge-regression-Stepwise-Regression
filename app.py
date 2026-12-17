import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import statsmodels.api as sm
import streamlit as st
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

import pipeline as P

# --------------------------------------------------------------------------- #
# Konfigurasi halaman
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="Prediksi CGPA Mahasiswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

WARNA = {"OLS": "#4C78A8", "Ridge": "#F58518", "Stepwise": "#54A24B"}
DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "raw", "Student_Depression_Dataset.csv")
sns.set_theme(style="whitegrid")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px;}
      h1, h2, h3 {letter-spacing: -0.01em;}
      div[data-testid="stMetric"] {
          background: rgba(120,130,150,0.08);
          border: 1px solid rgba(120,130,150,0.20);
          border-radius: 14px; padding: 14px 18px;
      }
      .hero {
          background: linear-gradient(120deg,#1f3b73 0%,#3a6ea5 55%,#54A24B 130%);
          color: #fff; padding: 30px 34px; border-radius: 18px; margin-bottom: 18px;
      }
      .hero h1 {color:#fff; margin:0 0 6px 0; font-size: 2.0rem;}
      .hero p  {color:#e8eefc; margin:0; font-size: 1.0rem;}
      .chip {display:inline-block; padding:3px 12px; margin:3px 6px 3px 0; border-radius:999px;
             background: rgba(120,130,150,0.15); font-size: 0.85rem;}
      .best {border-left: 5px solid #54A24B; background: rgba(84,162,75,0.10);
             padding: 14px 18px; border-radius: 8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data & model (di-cache)
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Membaca dataset…")
def _baca(sumber_bytes: bytes | None):
    import io

    sumber = io.BytesIO(sumber_bytes) if sumber_bytes else DATA_PATH
    return P.muat_data(sumber)


@st.cache_resource(show_spinner="Melatih model…")
def _latih(df: pd.DataFrame, alpha_ridge: float):
    X_raw, y = P.pisah_xy(df)
    prep = P.siapkan(X_raw, y)
    return X_raw, y, prep, P.latih_semua(prep, alpha_ridge)


@st.cache_resource(show_spinner="Menjalankan uji diagnostik…")
def _diag(df: pd.DataFrame, alpha_ridge: float, nama: str):
    _, _, prep, hasil = _latih(df, alpha_ridge)
    return P.diagnostik(nama, prep, hasil)


@st.cache_resource(show_spinner="Bootstrap Ridge (300 resampel)…")
def _ridge_extra(df: pd.DataFrame, alpha_ridge: float):
    _, _, prep, hasil = _latih(df, alpha_ridge)
    return P.analisis_ridge(prep, hasil)


def fmt(df, formatter=None, precision=4):
    """Styler: angka diformat, kolom teks dibiarkan."""
    if isinstance(formatter, str):  # mis. "{:.5f}" -> presisi (hanya berlaku utk kolom numerik)
        m = re.search(r"\.(\d+)f", formatter)
        precision = int(m.group(1)) if m else precision
        formatter = None
    return df.style.format(formatter, precision=precision, na_rep="-")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 🎓 Prediksi CGPA")
    st.caption("OLS · Ridge · Stepwise Regression")
    halaman = st.radio(
        "Navigasi",
        [
            "🏠 Beranda",
            "📊 Eksplorasi Data",
            "⚙️ Preprocessing",
            "📈 Pemodelan",
            "🧪 Uji Diagnostik",
            "🏆 Evaluasi Model",
            "🔮 Prediksi CGPA",
            "📝 Kesimpulan",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    alpha_ridge = st.slider("Alpha Ridge (λ)", 0.01, 100.0, 1.0, step=0.01, help="Default notebook: 1,0")
    unggah = st.file_uploader("Ganti dataset (opsional)", type=["csv"])
    st.caption("Format: CSV dengan kolom `CGPA`; kolom `ID` & `Depression` otomatis dikecualikan.")

try:
    df = _baca(unggah.getvalue() if unggah else None)
    X_raw, y, prep, hasil = _latih(df, alpha_ridge)
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memproses dataset: {e}")
    st.stop()

best = P.model_terbaik(hasil.evaluasi)

# --------------------------------------------------------------------------- #
# 1. Beranda
# --------------------------------------------------------------------------- #
if halaman == "🏠 Beranda":
    st.markdown(
        """
        <div class="hero">
          <h1>Analisis & Prediksi CGPA Mahasiswa</h1>
          <p>Perbandingan tiga metode regresi — OLS, Ridge Regression, dan Stepwise Regression —
          lengkap dengan uji asumsi, evaluasi model, dan prediksi interaktif.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah observasi", f"{len(df):,}".replace(",", "."))
    c2.metric("Variabel prediktor", X_raw.shape[1])
    c3.metric("Rata-rata CGPA", f"{y.mean():.2f}")
    c4.metric("Model terbaik", best["Kode"])

    st.subheader("Tujuan proyek")
    st.markdown(
        """
        1. Menganalisis karakteristik mahasiswa sebagai prediktor CGPA.
        2. Menerapkan regresi linear berganda (**OLS**) sebagai model dasar.
        3. Menerapkan **Ridge Regression** (regularisasi L2) untuk mengendalikan besar koefisien.
        4. Menerapkan **Stepwise Regression** (forward, kriteria AIC) untuk seleksi variabel.
        5. Menguji asumsi & diagnostik model (Jarque-Bera, Breusch-Pagan, VIF, Durbin-Watson, uji t, uji F, Ramsey RESET).
        6. Membandingkan performa model dengan R², MAE, dan RMSE.
        """
    )
    col_a, col_b = st.columns([1.1, 1])
    with col_a:
        st.subheader("Variabel")
        st.markdown("**Prediktor**")
        st.markdown("".join(f'<span class="chip">{c}</span>' for c in X_raw.columns), unsafe_allow_html=True)
        st.markdown("**Target**")
        st.markdown('<span class="chip">CGPA</span>', unsafe_allow_html=True)
        st.caption("Kolom ID dan Depression tidak digunakan sebagai prediktor.")
    with col_b:
        st.subheader("Ringkasan hasil")
        ev = hasil.evaluasi.set_index("Kode")[["R²", "MAE", "RMSE"]]
        st.dataframe(fmt(ev, formatter="{:.5f}"), width="stretch")
        st.markdown(
            f'<div class="best">🏆 <b>{best["Model"]}</b> memberi performa terbaik '
            f'(R² = {best["R²"]:.5f}, RMSE = {best["RMSE"]:.5f}).</div>',
            unsafe_allow_html=True,
        )
    st.info(
        f"Meski terbaik, R² hanya **{best['R²']*100:.2f}%** — prediktor yang tersedia hanya menjelaskan "
        "sebagian kecil variasi CGPA, sehingga kemampuan prediksi model masih terbatas.",
        icon="ℹ️",
    )
    st.caption("Sumber data: Kaggle – Student Depression Detection Dataset · Proyek UAS Analisis Numerik")

# --------------------------------------------------------------------------- #
# 2. Eksplorasi Data
# --------------------------------------------------------------------------- #
elif halaman == "📊 Eksplorasi Data":
    st.title("📊 Eksplorasi & Pemeriksaan Data")
    t1, t2, t3, t4 = st.tabs(["Dataset", "Missing & Outlier", "Distribusi", "Hubungan dengan CGPA"])

    with t1:
        c1, c2, c3 = st.columns(3)
        c1.metric("Baris (setelah CGPA kosong dibuang)", f"{df.shape[0]:,}".replace(",", "."))
        c2.metric("Kolom", df.shape[1])
        c3.metric("Kolom prediktor", X_raw.shape[1])
        st.dataframe(df.head(50), width="stretch", height=330)
        st.markdown("**Tipe data & statistik deskriptif**")
        a, b = st.columns([1, 2])
        a.dataframe(df.dtypes.astype(str).rename("Tipe"), width="stretch")
        b.dataframe(df.describe().T.round(3), width="stretch")

    with t2:
        st.markdown("**Missing value pada fitur**")
        miss = P.tabel_missing(X_raw)
        if (miss["Missing"] > 0).any():
            st.dataframe(miss[miss["Missing"] > 0], width="stretch")
        else:
            st.success("Tidak terdapat missing value pada fitur.")
        st.markdown("**Pemeriksaan outlier (metode IQR)**")
        iqr = P.tabel_iqr(X_raw)
        if iqr.empty:
            st.info("Tidak ada fitur numerik untuk diperiksa.")
        else:
            st.dataframe(fmt(iqr.set_index("Fitur"), formatter="{:.3f}"), width="stretch")
            kolom = st.columns(min(3, len(iqr)))
            for k, col in zip(kolom, iqr["Fitur"].tolist()[:3]):
                f = px.box(X_raw, x=col, title=f"Boxplot {col}", points="outliers")
                f.update_layout(height=280, margin=dict(l=10, r=10, t=45, b=10))
                k.plotly_chart(f, width="stretch")

    with t3:
        a, b = st.columns(2)
        f = px.histogram(df, x="CGPA", nbins=30, marginal="box", title="Distribusi CGPA")
        f.update_layout(height=380)
        a.plotly_chart(f, width="stretch")
        num_cols = X_raw.select_dtypes(include=np.number).columns.tolist()
        pilih = b.selectbox("Variabel numerik", num_cols)
        f = px.histogram(X_raw, x=pilih, nbins=30, marginal="box", title=f"Distribusi {pilih}")
        f.update_layout(height=380)
        b.plotly_chart(f, width="stretch")
        kat = [c for c in X_raw.columns if c not in num_cols]
        if kat:
            pk = st.selectbox("Variabel kategorikal", kat)
            vc = X_raw[pk].value_counts().reset_index()
            vc.columns = [pk, "Jumlah"]
            f = px.bar(vc, x=pk, y="Jumlah", text="Jumlah", color=pk, title=f"Sebaran {pk}")
            f.update_layout(height=340, showlegend=False)
            st.plotly_chart(f, width="stretch")

    with t4:
        num_cols = X_raw.select_dtypes(include=np.number).columns.tolist()
        kat = [c for c in X_raw.columns if c not in num_cols]
        a, b = st.columns(2)
        if kat:
            pk = a.selectbox("Bandingkan CGPA menurut", kat, key="kat_cgpa")
            f = px.box(df, x=pk, y="CGPA", color=pk, title=f"CGPA berdasarkan {pk}")
            f.update_layout(height=400, showlegend=False)
            a.plotly_chart(f, width="stretch")
        corr_df = pd.concat([X_raw[num_cols], y], axis=1).corr()
        f = px.imshow(corr_df.round(3), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                      title="Korelasi variabel numerik")
        f.update_layout(height=400)
        b.plotly_chart(f, width="stretch")

# --------------------------------------------------------------------------- #
# 3. Preprocessing
# --------------------------------------------------------------------------- #
elif halaman == "⚙️ Preprocessing":
    st.title("⚙️ Prapemrosesan Data")
    n_tr, n_te = len(prep.X_train), len(prep.X_test)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data training", n_tr)
    c2.metric("Data testing", n_te)
    c3.metric("Fitur sebelum", prep.X_train_raw.shape[1])
    c4.metric("Fitur sesudah", prep.X_train.shape[1])

    fig = px.pie(values=[n_tr, n_te], names=["Training (80%)", "Testing (20%)"], hole=0.55,
                 color_discrete_sequence=["#4C78A8", "#F58518"])
    fig.update_layout(height=300, margin=dict(t=10, b=10))
    a, b = st.columns([1, 1.4])
    a.plotly_chart(fig, width="stretch")
    with b:
        st.markdown(
            """
            **Tahapan**
            1. Split data **80% training / 20% testing** (`random_state=42`).
            2. **Imputasi** — median (numerik), modus (kategorikal).
            3. **StandardScaler** untuk variabel numerik.
            4. **One-Hot Encoding** (`drop='first'`) untuk variabel kategorikal.
            5. Fitur konstan (varians nol) dibuang.
            """
        )
        st.markdown("**Fitur numerik:** " + ", ".join(f"`{c}`" for c in prep.fitur_numerik))
        st.markdown("**Fitur kategorikal:** " + ", ".join(f"`{c}`" for c in prep.fitur_kategorik))
    st.markdown("**Fitur akhir setelah preprocessing** (5 baris pertama data training)")
    st.dataframe(prep.X_train.head().round(4), width="stretch")

# --------------------------------------------------------------------------- #
# 4. Pemodelan
# --------------------------------------------------------------------------- #
elif halaman == "📈 Pemodelan":
    st.title("📈 Pemodelan Regresi")
    t_ols, t_ridge, t_step = st.tabs(["OLS", f"Ridge (α = {alpha_ridge:g})", "Stepwise (Forward AIC)"])

    def plot_aktual_pred(kode):
        yt, yp = prep.y_test.values, hasil.pred[kode]
        lo, hi = min(yt.min(), yp.min()), max(yt.max(), yp.max())
        f = go.Figure()
        f.add_trace(go.Scatter(x=yt, y=yp, mode="markers", marker=dict(color=WARNA[kode], opacity=0.5), name="Data uji"))
        f.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="red", dash="dash"), name="Prediksi ideal"))
        f.update_layout(title=f"{kode}: Aktual vs Prediksi", xaxis_title="CGPA aktual", yaxis_title="CGPA prediksi", height=400)
        return f

    def plot_koef(tb, kode):
        d = tb.head(15).iloc[::-1]
        f = px.bar(d, x="Koefisien", y="Fitur", orientation="h", title=f"Koefisien {kode} (15 terbesar)",
                   color_discrete_sequence=[WARNA[kode]])
        f.update_layout(height=400)
        return f

    def blok(kode, model_label, intercept, tb):
        m = hasil.evaluasi.set_index("Kode").loc[kode]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Intercept", f"{intercept:.4f}")
        c2.metric("R²", f"{m['R²']:.4f}")
        c3.metric("MAE", f"{m['MAE']:.4f}")
        c4.metric("RMSE", f"{m['RMSE']:.4f}")
        a, b = st.columns(2)
        a.plotly_chart(plot_koef(tb, kode), width="stretch")
        b.plotly_chart(plot_aktual_pred(kode), width="stretch")
        with st.expander("Tabel koefisien lengkap"):
            st.dataframe(fmt(tb.set_index("Fitur"), formatter="{:.5f}"), width="stretch")

    with t_ols:
        st.caption("Model dasar regresi linear berganda dengan semua fitur hasil preprocessing.")
        blok("OLS", "OLS", hasil.ols.intercept_, hasil.koef_ols)

    with t_ridge:
        st.caption("Regularisasi L2 menyusutkan koefisien. Ubah **Alpha Ridge** di sidebar untuk melihat dampaknya.")
        blok("Ridge", "Ridge", hasil.ridge.intercept_, hasil.koef_ridge)
        st.markdown("##### Penyusutan koefisien & varians (OLS vs Ridge)")
        shrink, cond, ci = _ridge_extra(df, alpha_ridge)
        c1, c2 = st.columns(2)
        c1.metric("Condition number X'X", f"{cond[0]:,.2f}")
        c2.metric(f"Condition number X'X + {alpha_ridge:g}·I", f"{cond[1]:,.2f}")
        st.dataframe(fmt(shrink.set_index("Fitur"), formatter="{:.4f}"), width="stretch")
        st.markdown("##### Bootstrap CI 95% koefisien Ridge (B = 300; informal, bukan uji t)")
        ci2 = ci.sort_values("Koef Ridge")
        f = go.Figure(
            go.Scatter(
                x=ci2["Koef Ridge"], y=ci2["Fitur"], mode="markers",
                error_x=dict(type="data", symmetric=False,
                             array=ci2["CI 97,5%"] - ci2["Koef Ridge"],
                             arrayminus=ci2["Koef Ridge"] - ci2["CI 2,5%"]),
                marker=dict(color=WARNA["Ridge"], size=8),
            )
        )
        f.add_vline(x=0, line_dash="dash", line_color="red")
        f.update_layout(height=520, xaxis_title="Koefisien (CI 95%)")
        st.plotly_chart(f, width="stretch")
        st.dataframe(fmt(ci.set_index("Fitur"), formatter="{:.4f}"), width="stretch")

    with t_step:
        st.caption("Seleksi variabel bertahap: fitur ditambahkan selama AIC menurun.")
        if not hasil.fitur_step:
            st.warning("Tidak ada fitur yang menurunkan AIC; model hanya memakai intersep.")
        else:
            blok("Stepwise", "Stepwise", hasil.step.intercept_, hasil.koef_step)
            st.markdown(f"##### Fitur terpilih: {len(hasil.fitur_step)} dari {prep.X_train.shape[1]}")
            st.markdown("".join(f'<span class="chip">{f}</span>' for f in hasil.fitur_step), unsafe_allow_html=True)
            tak = [c for c in prep.X_train.columns if c not in hasil.fitur_step]
            if tak:
                st.markdown("**Tidak terpilih:** " + ", ".join(f"`{c}`" for c in tak))
            r = hasil.riwayat_step
            f = px.line(r, x="Langkah", y="AIC", markers=True, hover_data=["Fitur ditambahkan"], title="Penurunan AIC tiap langkah")
            f.update_traces(line_color=WARNA["Stepwise"])
            f.update_layout(height=340)
            st.plotly_chart(f, width="stretch")
            st.dataframe(fmt(r.set_index("Langkah"), formatter={"AIC": "{:.3f}"}), width="stretch")

# --------------------------------------------------------------------------- #
# 5. Uji Diagnostik
# --------------------------------------------------------------------------- #
elif halaman == "🧪 Uji Diagnostik":
    st.title("🧪 Uji Diagnostik & Asumsi Regresi")
    st.caption("Diuji pada data training, taraf signifikansi α = 0,05.")
    opsi = ["OLS", "Ridge"] + (["Stepwise"] if hasil.fitur_step else [])
    pilih = st.radio("Model", opsi, horizontal=True)
    d = _diag(df, alpha_ridge, pilih)

    st.markdown("##### Ringkasan tujuh pengujian")
    tb = d.tabel.drop(columns="Model")
    st.dataframe(
        tb.style.format({"Statistik": "{:.4f}", "p-value": "{:.4g}"}, na_rep="-"),
        width="stretch", hide_index=True,
    )
    if d.aic is not None:
        c1, c2 = st.columns(2)
        c1.metric("AIC", f"{d.aic:.3f}")
        c2.metric("BIC", f"{d.bic:.3f}")

    st.markdown("##### Plot diagnostik residual")
    resid, fitted, vif_df = d.resid, d.fitted, d.vif
    p = d.tabel.set_index("Pengujian")["p-value"]
    dw = d.tabel.set_index("Pengujian").loc["Durbin-Watson", "Statistik"]
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    sns.histplot(resid, kde=True, stat="density", ax=ax[0, 0])
    xs = np.linspace(resid.min(), resid.max(), 200)
    ax[0, 0].plot(xs, stats.norm.pdf(xs, resid.mean(), resid.std()), "r--", label="Kurva normal")
    ax[0, 0].set_title(f"Distribusi Residual (JB p={p['Jarque-Bera']:.3g})")
    ax[0, 0].legend()
    sm.qqplot(resid, line="45", fit=True, ax=ax[0, 1])
    ax[0, 1].set_title("Normal Q-Q Plot Residual")
    sns.scatterplot(x=fitted, y=resid, alpha=0.4, ax=ax[0, 2])
    ax[0, 2].axhline(0, color="red", linestyle="--")
    ax[0, 2].set_title(f"Residual vs Fitted (BP p={p['Breusch-Pagan']:.3g}; RESET p={p['Ramsey RESET']:.3g})")
    ax[0, 2].set_xlabel("Fitted"); ax[0, 2].set_ylabel("Residual")
    std_res = (resid - resid.mean()) / resid.std()
    sns.regplot(x=fitted, y=np.sqrt(np.abs(std_res)), lowess=True, ax=ax[1, 0],
                scatter_kws={"alpha": 0.3}, line_kws={"color": "red"})
    ax[1, 0].set_title("Scale-Location")
    ax[1, 0].set_xlabel("Fitted"); ax[1, 0].set_ylabel("sqrt(|residual terstandar|)")
    sns.barplot(data=vif_df.head(12), x="VIF", y="Fitur", ax=ax[1, 1])
    ax[1, 1].axvline(5, color="orange", linestyle="--", label="VIF = 5")
    ax[1, 1].axvline(10, color="red", linestyle="--", label="VIF = 10")
    ax[1, 1].legend(); ax[1, 1].set_title("VIF Tertinggi (maks. 12)")
    r_urut = resid.sort_index().values
    plot_acf(r_urut, ax=ax[1, 2], lags=min(20, len(r_urut) // 2 - 1), alpha=0.05)
    ax[1, 2].set_title(f"ACF Residual (DW={dw:.3f})")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("VIF per prediktor"):
        st.dataframe(fmt(vif_df.set_index("Fitur"), formatter={"VIF": "{:.4f}", "Tolerance": "{:.4f}"}),
                     width="stretch")
    if d.uji_t is not None:
        with st.expander("Uji t per koefisien (klasik vs robust HC3)"):
            st.dataframe(d.uji_t.round(5), width="stretch")

    st.info(
        "Durbin-Watson bersifat informatif saja karena data cross-sectional (urutan baris tidak bermakna waktu). "
        "Uji t & F tidak diterapkan secara standar pada Ridge karena estimatornya bias.",
        icon="ℹ️",
    )

# --------------------------------------------------------------------------- #
# 6. Evaluasi
# --------------------------------------------------------------------------- #
elif halaman == "🏆 Evaluasi Model":
    st.title("🏆 Evaluasi & Perbandingan Model")
    ev = hasil.evaluasi
    cols = st.columns(3)
    for c, (_, r) in zip(cols, ev.iterrows()):
        c.markdown(f"**{r['Model']}**")
        c.metric("R²", f"{r['R²']:.5f}")
        c.metric("MAE", f"{r['MAE']:.5f}")
        c.metric("RMSE", f"{r['RMSE']:.5f}")

    st.markdown("##### Tabel perbandingan (diurutkan RMSE)")
    st.dataframe(fmt(ev.sort_values("RMSE").set_index("Model").drop(columns="Kode"), formatter="{:.5f}"),
                 width="stretch")
    st.markdown("##### Peringkat per metrik")
    pr = P.peringkat(ev).drop(columns=["R²", "MAE", "RMSE", "Kode"]).set_index("Model")
    st.dataframe(pr, width="stretch")

    a, b, c = st.columns(3)
    for col, (m, asc) in zip((a, b, c), [("R²", False), ("MAE", True), ("RMSE", True)]):
        d = ev.sort_values(m, ascending=asc)
        f = px.bar(d, x=m, y="Kode", orientation="h", color="Kode", color_discrete_map=WARNA,
                   text=d[m].map("{:.5f}".format), title=f"Perbandingan {m}")
        f.update_layout(height=300, showlegend=False, yaxis_title=None)
        f.update_yaxes(autorange="reversed")
        col.plotly_chart(f, width="stretch")

    st.markdown(
        f'<div class="best">🏆 <b>Model terbaik: {best["Model"]}</b><br>'
        f'R² = {best["R²"]:.5f} · MAE = {best["MAE"]:.5f} · RMSE = {best["RMSE"]:.5f}<br>'
        "<small>Kriteria urut: R² tertinggi, lalu RMSE & MAE terendah.</small></div>",
        unsafe_allow_html=True,
    )
    st.warning(
        f"R² terbaik hanya {best['R²']*100:.2f}%: model menjelaskan sebagian kecil variasi CGPA pada data uji. "
        "Selisih antar model juga sangat kecil.",
        icon="⚠️",
    )

# --------------------------------------------------------------------------- #
# 7. Prediksi
# --------------------------------------------------------------------------- #
elif halaman == "🔮 Prediksi CGPA":
    st.title("🔮 Prediksi CGPA Mahasiswa")
    st.caption("Masukkan karakteristik mahasiswa, lalu bandingkan prediksi ketiga model.")

    num_cols = X_raw.select_dtypes(include=np.number).columns.tolist()
    kat_cols = [c for c in X_raw.columns if c not in num_cols]
    masukan = {}
    with st.form("form_prediksi"):
        kolom = st.columns(3)
        i = 0
        for c in num_cols:
            lo, hi, med = int(X_raw[c].min()), int(X_raw[c].max()), int(X_raw[c].median())
            with kolom[i % 3]:
                if hi - lo <= 40:
                    masukan[c] = st.slider(c, lo, hi, med)
                else:
                    masukan[c] = st.number_input(c, min_value=0, max_value=int(hi * 3), value=med, step=100)
            i += 1
        for c in kat_cols:
            with kolom[i % 3]:
                masukan[c] = st.selectbox(c, sorted(X_raw[c].dropna().unique()))
            i += 1
        kirim = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if kirim:
        baris = pd.DataFrame([masukan])[X_raw.columns]
        hp = P.prediksi_individu(hasil, baris)
        c1, c2, c3 = st.columns(3)
        for col, k in zip((c1, c2, c3), ["OLS", "Ridge", "Stepwise"]):
            col.metric(P.NAMA_MODEL[k], f"{hp[k]:.3f}")
        f = go.Figure(go.Bar(x=list(hp.keys()), y=list(hp.values()), marker_color=[WARNA[k] for k in hp],
                             text=[f"{v:.3f}" for v in hp.values()], textposition="outside"))
        f.add_hline(y=y.mean(), line_dash="dash", annotation_text=f"Rata-rata CGPA data: {y.mean():.3f}")
        f.update_layout(height=360, yaxis_title="CGPA prediksi", yaxis_range=[0, max(4.0, max(hp.values()) + 0.3)])
        st.plotly_chart(f, width="stretch")
        st.caption(
            f"Perkiraan galat tipikal: ± {best['MAE']:.2f} (MAE) pada data uji. "
            f"Model hanya menjelaskan ~{best['R²']*100:.1f}% variasi CGPA, sehingga hasil ini hanya perkiraan kasar."
        )

    st.divider()
    st.markdown("##### Prediksi massal dari CSV")
    up = st.file_uploader("Unggah CSV mahasiswa (tanpa kolom CGPA juga boleh)", type=["csv"], key="batch")
    if up is not None:
        try:
            b = pd.read_csv(up, sep=None, engine="python", encoding="utf-8-sig")
            b.columns = b.columns.astype(str).str.strip()
            hilang = [c for c in X_raw.columns if c not in b.columns]
            if hilang:
                st.error(f"Kolom berikut tidak ada di file: {hilang}")
            else:
                Xb = b[X_raw.columns].copy()
                for c in num_cols:
                    Xb[c] = pd.to_numeric(Xb[c].astype(str).str.replace(",", ".", regex=False), errors="coerce")
                A = prep.preprocessor.transform(Xb)
                Xp = pd.DataFrame(A, columns=prep.preprocessor.get_feature_names_out())[prep.kolom_aktif]
                out = b.copy()
                out["CGPA_pred_OLS"] = hasil.ols.predict(Xp)
                out["CGPA_pred_Ridge"] = hasil.ridge.predict(Xp)
                out["CGPA_pred_Stepwise"] = (
                    hasil.step.predict(Xp[hasil.fitur_step]) if hasil.fitur_step else hasil.step.intercept_
                )
                st.dataframe(out.head(100), width="stretch")
                st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"),
                                   "prediksi_cgpa.csv", "text/csv")
        except Exception as e:  # noqa: BLE001
            st.error(f"Gagal memproses file: {e}")

# --------------------------------------------------------------------------- #
# 8. Kesimpulan
# --------------------------------------------------------------------------- #
elif halaman == "📝 Kesimpulan":
    st.title("📝 Kesimpulan & Keterbatasan")
    ev = hasil.evaluasi.set_index("Kode")
    st.markdown(
        f"""
        ### Kesimpulan
        Dari tiga metode yang dibandingkan, **{best['Model']}** memberikan performa terbaik pada data uji
        (R² = {best['R²']:.5f}, MAE = {best['MAE']:.5f}, RMSE = {best['RMSE']:.5f}).
        Pada pengaturan saat ini, selisih antar metode sangat kecil
        (R² OLS {ev.loc['OLS','R²']:.5f} · Ridge {ev.loc['Ridge','R²']:.5f} · Stepwise {ev.loc['Stepwise','R²']:.5f}).

        Namun ketiga model hanya menjelaskan sekitar **{best['R²']*100:.2f}%** variasi CGPA, sehingga
        kemampuan prediksinya masih terbatas.

        ### Keterbatasan
        - Nilai R² ketiga model relatif rendah.
        - Prediktor yang tersedia belum menjelaskan sebagian besar variasi CGPA.
        - Evaluasi memakai satu kali pembagian training/testing (tanpa validasi silang).
        - Uji diagnostik menunjukkan sejumlah asumsi klasik (mis. normalitas residual, homoskedastisitas) tidak terpenuhi sepenuhnya.
        - Peluang perbaikan: rekayasa fitur, penambahan variabel, dan model non-linear.
        """
    )
    st.divider()
    st.caption("Teknologi: Python · Pandas · NumPy · Scikit-learn · Statsmodels · SciPy · Plotly · Matplotlib · Seaborn · Streamlit")
