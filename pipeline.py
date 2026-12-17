"""
Pipeline analisis & pemodelan CGPA.
Logika disalin dari notebook `UAS_ANMUL__FIXipynb.ipynb` agar hasil aplikasi
identik dengan hasil notebook (split 80/20, random_state=42).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson, jarque_bera

warnings.filterwarnings("ignore")

ALPHA_UJI = 0.05
RANDOM_STATE = 42
TEST_SIZE = 0.20

NAMA_MODEL = {
    "OLS": "Regresi Linier Berganda (OLS)",
    "Ridge": "Ridge Regression",
    "Stepwise": "Stepwise Regression",
}

STATUS_UJI = {
    "OLS": {
        t: "Wajib (model utama)"
        for t in ["Jarque-Bera", "Breusch-Pagan", "VIF", "Durbin-Watson", "Uji t", "Uji F", "Ramsey RESET"]
    },
    "Ridge": {
        "Jarque-Bera": "Boleh",
        "Breusch-Pagan": "Boleh",
        "VIF": "Dilaporkan",
        "Durbin-Watson": "Jika urutan relevan",
        "Uji t": "Tidak diterapkan standar",
        "Uji F": "Tidak diterapkan standar",
        "Ramsey RESET": "Tambahan (tafsir disesuaikan)",
    },
    "Stepwise": {
        t: "Sebaiknya diuji"
        for t in ["Jarque-Bera", "Breusch-Pagan", "VIF", "Durbin-Watson", "Uji t", "Uji F", "Ramsey RESET"]
    },
}


# --------------------------------------------------------------------------- #
# 1. Data
# --------------------------------------------------------------------------- #
def muat_data(sumber) -> pd.DataFrame:
    """Baca CSV (path / file-like) dan rapikan seperti di notebook."""
    df = pd.read_csv(sumber, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.astype(str).str.replace("\ufeff", "", regex=False).str.strip()
    if "CGPA" not in df.columns:
        raise ValueError(f"Kolom 'CGPA' tidak ditemukan. Kolom tersedia: {df.columns.tolist()}")
    df["CGPA"] = pd.to_numeric(df["CGPA"].astype(str).str.replace(",", ".", regex=False), errors="coerce")
    return df.dropna(subset=["CGPA"]).reset_index(drop=True)


def pisah_xy(df: pd.DataFrame):
    dikecualikan = [c for c in df.columns if c.lower() in {"id", "depression"}]
    X_raw = df.drop(columns=["CGPA"] + dikecualikan, errors="ignore").copy()
    y = df["CGPA"].astype(float)
    for col in X_raw.columns:
        if not pd.api.types.is_numeric_dtype(X_raw[col]):
            kandidat = pd.to_numeric(X_raw[col].astype(str).str.replace(",", ".", regex=False), errors="coerce")
            n = X_raw[col].notna().sum()
            if n and kandidat.notna().sum() / n >= 0.90:
                X_raw[col] = kandidat
    return X_raw, y


def tabel_missing(X_raw: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {"Missing": X_raw.isna().sum(), "Persentase (%)": (X_raw.isna().mean() * 100).round(2)}
    ).sort_values("Missing", ascending=False)


def tabel_iqr(X_raw: pd.DataFrame) -> pd.DataFrame:
    baris = []
    for col in X_raw.select_dtypes(include=np.number).columns:
        s = X_raw[col].dropna()
        if s.empty:
            continue
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < lo) | (s > hi)).sum())
        baris.append(
            {
                "Fitur": col, "Q1": q1, "Q3": q3, "IQR": iqr, "Batas bawah": lo,
                "Batas atas": hi, "Jumlah outlier": n, "Persentase outlier (%)": 100 * n / len(s),
            }
        )
    return pd.DataFrame(baris)


# --------------------------------------------------------------------------- #
# 2. Preprocessing
# --------------------------------------------------------------------------- #
@dataclass
class Prep:
    X_train_raw: pd.DataFrame
    X_test_raw: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    preprocessor: ColumnTransformer
    fitur_numerik: list
    fitur_kategorik: list
    kolom_aktif: list = field(default_factory=list)


def siapkan(X_raw: pd.DataFrame, y: pd.Series) -> Prep:
    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(X_raw, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    num = X_tr_raw.select_dtypes(include=np.number).columns.tolist()
    cat = [c for c in X_tr_raw.columns if c not in num]

    encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", encoder)])
    trf = []
    if num:
        trf.append(("num", num_pipe, num))
    if cat:
        trf.append(("cat", cat_pipe, cat))
    prep = ColumnTransformer(trf, remainder="drop", verbose_feature_names_out=False)

    A_tr = prep.fit_transform(X_tr_raw)
    A_te = prep.transform(X_te_raw)
    nama = prep.get_feature_names_out()
    X_tr = pd.DataFrame(A_tr, columns=nama, index=X_tr_raw.index)
    X_te = pd.DataFrame(A_te, columns=nama, index=X_te_raw.index)
    aktif = X_tr.columns[X_tr.nunique(dropna=False) > 1]
    return Prep(X_tr_raw, X_te_raw, y_tr, y_te, X_tr[aktif].copy(), X_te[aktif].copy(), prep, num, cat, list(aktif))


# --------------------------------------------------------------------------- #
# 3. Model
# --------------------------------------------------------------------------- #
def forward_stepwise_aic(X: pd.DataFrame, y: pd.Series):
    """Forward stepwise berbasis AIC. Mengembalikan (fitur_terpilih, riwayat)."""
    terpilih, sisa = [], list(X.columns)
    aic_terbaik = sm.OLS(y, sm.add_constant(pd.DataFrame(index=X.index), has_constant="add")).fit().aic
    riwayat = [{"Langkah": 0, "Fitur ditambahkan": "(hanya intersep)", "AIC": aic_terbaik}]
    while sisa:
        kandidat = []
        for f in sisa:
            m = sm.OLS(y, sm.add_constant(X[terpilih + [f]], has_constant="add")).fit()
            kandidat.append((m.aic, f))
        aic_baru, f_baru = min(kandidat, key=lambda t: t[0])
        if aic_baru < aic_terbaik:
            terpilih.append(f_baru)
            sisa.remove(f_baru)
            aic_terbaik = aic_baru
            riwayat.append({"Langkah": len(terpilih), "Fitur ditambahkan": f_baru, "AIC": aic_baru})
        else:
            break
    return terpilih, pd.DataFrame(riwayat)


def metrik(aktual, prediksi) -> dict:
    return {
        "R²": r2_score(aktual, prediksi),
        "MAE": mean_absolute_error(aktual, prediksi),
        "RMSE": float(np.sqrt(mean_squared_error(aktual, prediksi))),
    }


@dataclass
class Hasil:
    prep: Prep
    alpha_ridge: float
    ols: LinearRegression
    ridge: Ridge
    step: LinearRegression
    fitur_step: list
    riwayat_step: pd.DataFrame
    pred: dict
    evaluasi: pd.DataFrame
    koef_ols: pd.DataFrame
    koef_ridge: pd.DataFrame
    koef_step: pd.DataFrame


def latih_semua(prep: Prep, alpha_ridge: float = 1.0) -> Hasil:
    Xtr, Xte, ytr, yte = prep.X_train, prep.X_test, prep.y_train, prep.y_test

    ols = LinearRegression().fit(Xtr, ytr)
    ridge = Ridge(alpha=alpha_ridge).fit(Xtr, ytr)
    fitur_step, riwayat = forward_stepwise_aic(Xtr, ytr)

    step = LinearRegression()
    if fitur_step:
        step.fit(Xtr[fitur_step], ytr)
        p_step = step.predict(Xte[fitur_step])
    else:
        step.fit(np.zeros((len(ytr), 1)), ytr)
        p_step = np.repeat(ytr.mean(), len(yte))

    pred = {"OLS": ols.predict(Xte), "Ridge": ridge.predict(Xte), "Stepwise": p_step}
    ev = pd.DataFrame([{"Model": NAMA_MODEL[k], "Kode": k, **metrik(yte, p)} for k, p in pred.items()])

    def _koef(nama, koef):
        return pd.DataFrame({"Fitur": nama, "Koefisien": koef}).sort_values("Koefisien", key=np.abs, ascending=False)

    return Hasil(
        prep, alpha_ridge, ols, ridge, step, fitur_step, riwayat, pred, ev,
        _koef(Xtr.columns, ols.coef_), _koef(Xtr.columns, ridge.coef_),
        _koef(fitur_step, step.coef_) if fitur_step else pd.DataFrame(columns=["Fitur", "Koefisien"]),
    )


def model_terbaik(ev: pd.DataFrame) -> pd.Series:
    return ev.sort_values(by=["R²", "RMSE", "MAE"], ascending=[False, True, True]).iloc[0]


def peringkat(ev: pd.DataFrame) -> pd.DataFrame:
    p = ev.copy()
    p["Peringkat R²"] = p["R²"].rank(ascending=False, method="min").astype(int)
    p["Peringkat MAE"] = p["MAE"].rank(ascending=True, method="min").astype(int)
    p["Peringkat RMSE"] = p["RMSE"].rank(ascending=True, method="min").astype(int)
    return p


def prediksi_individu(hasil: Hasil, baris: pd.DataFrame) -> dict:
    """Prediksi CGPA ketiga model untuk satu/lebih baris data mentah."""
    A = hasil.prep.preprocessor.transform(baris)
    X = pd.DataFrame(A, columns=hasil.prep.preprocessor.get_feature_names_out())[hasil.prep.kolom_aktif]
    out = {"OLS": float(hasil.ols.predict(X)[0]), "Ridge": float(hasil.ridge.predict(X)[0])}
    out["Stepwise"] = (
        float(hasil.step.predict(X[hasil.fitur_step])[0]) if hasil.fitur_step else float(hasil.step.intercept_)
    )
    return out


# --------------------------------------------------------------------------- #
# 4. Diagnostik
# --------------------------------------------------------------------------- #
def _baris(uji, stat, p, keputusan, catatan=""):
    return {"Pengujian": uji, "Statistik": stat, "p-value": p, "Keputusan": keputusan, "Catatan": catatan}


def hitung_vif(X: pd.DataFrame) -> pd.DataFrame:
    Xc = sm.add_constant(X, has_constant="add")
    baris = []
    for i, col in enumerate(X.columns, start=1):
        try:
            v = variance_inflation_factor(Xc.values.astype(float), i)
        except Exception:
            v = np.nan
        baris.append({"Fitur": col, "VIF": v})
    out = pd.DataFrame(baris).sort_values("VIF", ascending=False).reset_index(drop=True)
    out["Tolerance"] = 1 / out["VIF"]
    out["Interpretasi"] = np.select(
        [out["VIF"] >= 10, out["VIF"] >= 5],
        ["Indikasi multikolinearitas tinggi", "Perlu diperhatikan"],
        default="Tidak menunjukkan multikolinearitas tinggi",
    )
    return out


def _ramsey_reset(resid, X, fitted, powers=(2, 3), catatan=""):
    z = (fitted - fitted.mean()) / fitted.std(ddof=0)
    Z = pd.DataFrame({f"fit_pow{p}": z**p for p in powers}, index=X.index)
    exog = pd.concat([sm.add_constant(X, has_constant="add"), Z], axis=1)
    aux = sm.OLS(resid, exog).fit()
    R = np.zeros((len(powers), exog.shape[1]))
    for i, c in enumerate(Z.columns):
        R[i, exog.columns.get_loc(c)] = 1.0
    ft = aux.f_test(R)
    F, p = float(np.squeeze(ft.fvalue)), float(np.squeeze(ft.pvalue))
    kep = (
        "Gagal menolak H0: tidak ada bukti salah spesifikasi"
        if p > ALPHA_UJI
        else "Tolak H0: indikasi salah spesifikasi / nonlinearitas"
    )
    return _baris("Ramsey RESET", F, p, kep, f"suku pangkat {list(powers)} dari nilai fitted. {catatan}")


def tabel_uji_t(m, m_hc3) -> pd.DataFrame:
    t = pd.DataFrame(
        {
            "Koefisien": m.params, "Std.Error": m.bse, "t-statistic": m.tvalues,
            "p-value": m.pvalues, "p-value HC3 (robust)": m_hc3.pvalues,
        }
    )
    t["Keputusan (α 0,05)"] = np.where(t["p-value"] < ALPHA_UJI, "Signifikan", "Tidak signifikan")
    t["Keputusan HC3"] = np.where(t["p-value HC3 (robust)"] < ALPHA_UJI, "Signifikan", "Tidak signifikan")
    return t


@dataclass
class Diagnostik:
    nama: str
    tabel: pd.DataFrame
    vif: pd.DataFrame
    resid: pd.Series
    fitted: pd.Series
    uji_t: pd.DataFrame | None
    aic: float | None
    bic: float | None


def diagnostik(nama: str, prep: Prep, hasil: Hasil) -> Diagnostik:
    ytr = prep.y_train
    if nama == "Stepwise":
        if not hasil.fitur_step:
            raise ValueError("Stepwise tidak memilih fitur apa pun (model hanya intersep).")
        X = prep.X_train[hasil.fitur_step]
    else:
        X = prep.X_train

    model_sm = model_hc3 = None
    if nama == "Ridge":
        fitted = pd.Series(hasil.ridge.predict(X), index=X.index)
    else:
        Xc = sm.add_constant(X, has_constant="add")
        model_sm = sm.OLS(ytr, Xc).fit()
        model_hc3 = sm.OLS(ytr, Xc).fit(cov_type="HC3")
        fitted = pd.Series(model_sm.fittedvalues.values, index=X.index)

    resid = pd.Series(ytr.values - fitted.values, index=X.index)
    X_const = sm.add_constant(X, has_constant="add")
    vif_df = hitung_vif(X)

    # Jarque-Bera
    jb, p_jb, skew, kurt = jarque_bera(np.asarray(resid))
    r_jb = _baris(
        "Jarque-Bera", jb, p_jb,
        "Gagal menolak H0: residual konsisten dengan normal" if p_jb > ALPHA_UJI else "Tolak H0: residual tidak normal",
        f"skewness={skew:.3f}; kurtosis={kurt:.3f}",
    )
    # Breusch-Pagan
    lm, p_lm, f, p_f = het_breuschpagan(resid, X_const)
    r_bp = _baris(
        "Breusch-Pagan", lm, p_lm,
        "Gagal menolak H0: tidak ada bukti heteroskedastisitas" if p_lm > ALPHA_UJI else "Tolak H0: indikasi heteroskedastisitas",
        f"F={f:.4f}; p(F)={p_f:.4g}",
    )
    # VIF
    vmax = vif_df["VIF"].max()
    r_vif = _baris(
        "VIF", vmax, np.nan,
        "VIF < 5: tidak ada multikolinearitas bermasalah" if vmax < 5
        else "5 ≤ VIF < 10: perlu diperhatikan" if vmax < 10 else "VIF ≥ 10: multikolinearitas tinggi",
        f"VIF maksimum pada '{vif_df.iloc[0]['Fitur']}'",
    )
    # Durbin-Watson
    dw = durbin_watson(resid.sort_index().values)
    kep_dw = (
        "Tidak ada indikasi autokorelasi orde-1" if 1.5 <= dw <= 2.5
        else "Indikasi autokorelasi positif" if dw < 1.5 else "Indikasi autokorelasi negatif"
    )
    r_dw = _baris("Durbin-Watson", dw, np.nan, kep_dw,
                  "Informatif saja: data cross-sectional, urutan baris tidak bermakna waktu (aturan praktis 1,5–2,5)")
    # Uji t & F
    if model_sm is not None:
        t_df = tabel_uji_t(model_sm, model_hc3).drop(index="const", errors="ignore")
        n_sig = int((t_df["p-value"] < ALPHA_UJI).sum())
        n_hc3 = int((t_df["p-value HC3 (robust)"] < ALPHA_UJI).sum())
        k = len(t_df)
        r_t = _baris("Uji t", n_sig, np.nan, f"{n_sig} dari {k} prediktor signifikan (α 0,05)",
                     f"Dengan SE robust HC3: {n_hc3} dari {k}")
        r_f = _baris(
            "Uji F", model_sm.fvalue, model_sm.f_pvalue,
            "Tolak H0: model signifikan secara simultan" if model_sm.f_pvalue < ALPHA_UJI
            else "Gagal menolak H0: model tidak signifikan secara simultan",
            f"F robust HC3: p={model_hc3.f_pvalue:.4g}; R²={model_sm.rsquared:.4f}; Adj R²={model_sm.rsquared_adj:.4f}",
        )
        uji_t_full, aic, bic = tabel_uji_t(model_sm, model_hc3), model_sm.aic, model_sm.bic
    else:
        ket = "Tidak diterapkan secara standar pada Ridge (estimator bias; lihat bootstrap CI)"
        r_t, r_f = _baris("Uji t", np.nan, np.nan, ket), _baris("Uji F", np.nan, np.nan, ket)
        uji_t_full, aic, bic = None, None, None

    r_reset = _ramsey_reset(
        resid, X, fitted,
        catatan="Dihitung dari residual Ridge; tafsir disesuaikan (estimator bias)." if nama == "Ridge" else "",
    )

    tabel = pd.DataFrame([r_jb, r_bp, r_vif, r_dw, r_t, r_f, r_reset])
    tabel.insert(0, "Model", nama)
    tabel.insert(2, "Status", [STATUS_UJI[nama][t] for t in tabel["Pengujian"]])
    return Diagnostik(nama, tabel, vif_df, resid, fitted, uji_t_full, aic, bic)


def analisis_ridge(prep: Prep, hasil: Hasil, n_boot: int = 300):
    """Perbandingan koefisien/varians OLS vs Ridge + bootstrap CI."""
    Xtr, ytr, a = prep.X_train, prep.y_train, hasil.alpha_ridge
    Xc = Xtr.values - Xtr.values.mean(axis=0)
    XtX = Xc.T @ Xc
    I = np.eye(XtX.shape[0])
    A = np.linalg.pinv(XtX + a * I)
    var_r = np.diag(A @ XtX @ A)
    var_o = np.diag(np.linalg.pinv(XtX))
    shrink = pd.DataFrame(
        {
            "Fitur": Xtr.columns, "Koef OLS": hasil.ols.coef_, "Koef Ridge": hasil.ridge.coef_,
            "Rasio |Ridge|/|OLS|": np.abs(hasil.ridge.coef_) / np.abs(hasil.ols.coef_),
            "Rasio Var Ridge/OLS": var_r / var_o,
        }
    ).sort_values("Rasio Var Ridge/OLS")
    cond = (np.linalg.cond(XtX), np.linalg.cond(XtX + a * I))

    rng = np.random.default_rng(42)
    n = len(Xtr)
    boot = np.empty((n_boot, Xtr.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = Ridge(alpha=a).fit(Xtr.iloc[idx], ytr.iloc[idx]).coef_
    ci = pd.DataFrame(
        {
            "Fitur": Xtr.columns, "Koef Ridge": hasil.ridge.coef_,
            "CI 2,5%": np.percentile(boot, 2.5, axis=0), "CI 97,5%": np.percentile(boot, 97.5, axis=0),
        }
    )
    ci["CI memuat 0?"] = np.where((ci["CI 2,5%"] <= 0) & (ci["CI 97,5%"] >= 0), "Ya", "Tidak")
    ci = ci.sort_values("Koef Ridge", key=np.abs, ascending=False)
    return shrink, cond, ci
