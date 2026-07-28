"""
==========================================================================
  DASHBOARD STREAMLIT - PREDIKSI ANN
  Tugas Akhir - Achmad Fahmi Muhajir
  Cara jalankan: streamlit run dashboard_streamlit.py
==========================================================================
"""

import streamlit as st # type: ignore
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pickle, os, warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
# KONFIGURASI PATH
# ─────────────────────────────────────────
PATH_DENGAN   = r"D:\TUGAS AKHIR\PENGAMBILAN DATA\dataset_dengan_getaran.csv"
PATH_TANPA    = r"D:\TUGAS AKHIR\PENGAMBILAN DATA\dataset_tanpa_getaran.csv"
PKL_REDAMAN   = r"D:\TUGAS AKHIR\PENGAMBILAN DATA\output_ann\1_hasil_ann\model_ann_redaman.pkl"
PKL_BER       = r"D:\TUGAS AKHIR\PENGAMBILAN DATA\output_ann\1_hasil_ann\model_ann_ber.pkl"

# Parameter sistem
AF, AS, AK, A_SPLITTER = 0.20, 0.10, 0.25, 14.16
PTX = 4.0

# Skenario link representatif
SKENARIO_LINKS = [
    {'L': 3.0, 'ns': 5, 'nk': 10, 'label': 'L=3km | ns=5 | nk=10'},
    {'L': 3.0, 'ns': 7, 'nk': 14, 'label': 'L=3km | ns=7 | nk=14'},
    {'L': 6.0, 'ns': 5, 'nk': 10, 'label': 'L=6km | ns=5 | nk=10'},
    {'L': 6.0, 'ns': 7, 'nk': 14, 'label': 'L=6km | ns=7 | nk=14'},
    {'L': 9.0, 'ns': 5, 'nk': 10, 'label': 'L=9km | ns=5 | nk=10'},
    {'L': 9.0, 'ns': 7, 'nk': 14, 'label': 'L=9km | ns=7 | nk=14'},
]

SUMBER_LIST  = ['Tanpa Getaran', 'Kendaraan Ringan', 'Kereta Komuter', 'Pengeboran Tanah']
FREK_TENGAH  = {'Tanpa Getaran': 0, 'Kendaraan Ringan': 16, 'Kereta Komuter': 30, 'Pengeboran Tanah': 60}
AB_TENGAH    = {'Tanpa Getaran': 0, 'Kendaraan Ringan': 0.08, 'Kereta Komuter': 0.15, 'Pengeboran Tanah': 0.30}
WARNA        = ['#2a78d6', '#1baf7a', '#eb6834', '#e34948']
FREK_RANGE   = {
    'Tanpa Getaran':   (0, 0),
    'Kendaraan Ringan': (7, 25),
    'Kereta Komuter':  (10, 50),
    'Pengeboran Tanah': (20, 100),
}

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Dashboard Prediksi ANN — TA Fahmi",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.metric-box {
    background: #f8f7f4;
    border: 1px solid #e5e4e0;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
}
.metric-label { font-size: 12px; color: #888; margin-bottom: 4px; }
.metric-value { font-size: 22px; font-weight: 700; color: #0f0f0e; }
.metric-unit  { font-size: 11px; color: #aaa; }
.metric-delta { font-size: 11px; font-weight: 600; margin-top: 2px; }
.status-ok   { background:#e1f5ee; color:#0f6e56; padding:10px 14px; border-radius:8px; font-weight:600; }
.status-warn { background:#faeeda; color:#854f0b; padding:10px 14px; border-radius:8px; font-weight:600; }
.status-err  { background:#fcebeb; color:#a32d2d; padding:10px 14px; border-radius:8px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# LOAD MODEL DAN DATA
# ─────────────────────────────────────────
@st.cache_resource
def load_models():
    try:
        with open(PKL_REDAMAN, 'rb') as f: mdl_r = pickle.load(f)
        with open(PKL_BER,     'rb') as f: mdl_b = pickle.load(f)
        return mdl_r, mdl_b, True
    except Exception as e:
        return None, None, str(e)

@st.cache_data
def load_data():
    try:
        df_g = pd.read_csv(PATH_DENGAN)
        df_t = pd.read_csv(PATH_TANPA)
        return df_g, df_t, True
    except Exception as e:
        return None, None, str(e)

def prediksi_red(mdl_r, L, ns, nk, frek, ab):
    X = np.array([[L, ns, nk, frek, ab]])
    X_s = mdl_r['sc_X'].transform(X)
    return float(mdl_r['sc_y'].inverse_transform(mdl_r['ann'].predict(X_s).reshape(-1,1))[0][0])

def prediksi_ber(mdl_b, L, ns, nk, frek, ab):
    X = np.array([[L, ns, nk, frek, ab]])
    X_s = mdl_b['sc_X'].transform(X)
    log_val = float(mdl_b['sc_y'].inverse_transform(mdl_b['ann'].predict(X_s).reshape(-1,1))[0][0])
    return 10 ** log_val, log_val

# ─────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────
st.title("📡 Dashboard Prediksi ANN — Pengaruh Getaran pada Jaringan Serat Optik")
st.caption("Tugas Akhir · Achmad Fahmi Muhajir · Model FNN ReLU + Adam · Normalisasi Min-Max")
st.divider()

# Load model dan data
mdl_r, mdl_b, model_ok = load_models()
df_g, df_t, data_ok = load_data()

if model_ok is not True:
    st.error(f"⚠️ Model .pkl tidak ditemukan: {model_ok}")
    st.info("Pastikan sudah menjalankan `ann_8020_final.py` terlebih dahulu dan file .pkl tersimpan di folder output_ann/1_hasil_ann/")
    USE_MODEL = False
else:
    USE_MODEL = True
    st.success("✅ Model ANN berhasil dimuat")

# ─────────────────────────────────────────
# TABS
# ─────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "🎛️ Prediksi Interaktif",
    "📊 Perbandingan Skenario",
    "📋 Tabel Semua Skenario",
    "📈 Eksplorasi Dataset"
])

# ══════════════════════════════════════════
# TAB 1 — PREDIKSI INTERAKTIF
# ══════════════════════════════════════════
with tab1:
    st.subheader("Prediksi Real-time Berdasarkan Parameter Jaringan")

    col_left, col_right = st.columns([1, 1.6])

    with col_left:
        st.markdown("#### Parameter Jaringan")
        L  = st.slider("Panjang kabel L (km)", 1.0, 10.0, 5.0, 0.1)
        ns = st.selectbox("Jumlah splice (ns)", [5, 6, 7], index=1)
        nk = st.selectbox("Jumlah konektor (nk)", [0, 2, 4, 6, 8, 10, 12, 14], index=5)

        st.markdown("#### Kondisi Getaran")
        sumber = st.selectbox("Sumber getaran", SUMBER_LIST)

        fMin, fMax = FREK_RANGE[sumber]
        if sumber == 'Tanpa Getaran':
            frek = 0
            ab   = 0.0
            st.info("Tidak ada getaran — frekuensi = 0 Hz, αb = 0 dB")
        else:
            frek = st.slider(f"Frekuensi ({fMin}–{fMax} Hz)", fMin, fMax, (fMin+fMax)//2, 1)
            ab   = round(frek / 200, 4)
            st.markdown(f"**Redaman tambahan αb** = {frek}/200 = **{ab:.4f} dB** *(linear scaling)*")

    with col_right:
        st.markdown("#### Hasil Prediksi ANN")

        if USE_MODEL:
            red      = prediksi_red(mdl_r, L, ns, nk, frek, ab)
            ber, ber_log = prediksi_ber(mdl_b, L, ns, nk, frek, ab)
            red_base = prediksi_red(mdl_r, L, ns, nk, 0, 0)
            _, ber_log_base = prediksi_ber(mdl_b, L, ns, nk, 0, 0)
        else:
            red = AF*L + ns*AS + nk*AK + A_SPLITTER + ab
            red_base = AF*L + ns*AS + nk*AK + A_SPLITTER
            ber_log = -60 + 2*ab
            ber_log_base = -60.0
            ber = 10**ber_log

        prx    = PTX - red
        margin = 28 - red
        delta_r = round(red - red_base, 4)
        delta_b = round(ber_log - ber_log_base, 2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Redaman Total", f"{red:.4f} dB",
                  delta=f"{delta_r:+.4f} dB vs baseline" if sumber != 'Tanpa Getaran' else None,
                  delta_color="inverse")
        c2.metric("Daya Terima Prx", f"{prx:.4f} dBm")
        c3.metric("BER (log₁₀)", f"10^{ber_log:.1f}",
                  delta=f"{delta_b:+.2f} log vs baseline" if sumber != 'Tanpa Getaran' else None,
                  delta_color="inverse")
        c4.metric("Power Margin", f"{margin:.4f} dB")

        st.divider()

        # Tabel rincian
        info_df = pd.DataFrame({
            'Parameter': ['Redaman total', 'Batas maks GPON B+', 'Daya terima Prx',
                         'Sensitivitas receiver', 'Power margin', 'Daya transmitter Ptx'],
            'Nilai': [f"{red:.4f} dB", "28.00 dB", f"{prx:.4f} dBm",
                     "−27.00 dBm", f"{margin:.4f} dB", f"+{PTX:.2f} dBm"],
            'Status': [
                "✅ Layak" if red <= 28 else "❌ Melebihi batas",
                "—", "✅ Layak" if prx >= -27 else "❌ Di bawah sensitivitas",
                "—",
                "✅ Aman" if margin > 4 else ("⚠️ Terbatas" if margin > 0 else "❌ Tidak cukup"),
                "—"
            ]
        })
        st.dataframe(info_df, hide_index=True, use_container_width=True)

        # Status kelayakan
        if red <= 28 and margin > 4:
            st.markdown(f'<div class="status-ok">✅ LINK LAYAK BEROPERASI — Power margin {margin:.2f} dB</div>', unsafe_allow_html=True)
        elif red <= 28:
            st.markdown(f'<div class="status-warn">⚠️ LINK LAYAK, MARGIN TERBATAS — {margin:.2f} dB tersisa</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="status-err">❌ LINK TIDAK LAYAK — Redaman {red:.2f} dB melebihi batas 28 dB</div>', unsafe_allow_html=True)

# ══════════════════════════════════════════
# TAB 2 — PERBANDINGAN SKENARIO
# ══════════════════════════════════════════
with tab2:
    st.subheader("Perbandingan Prediksi per Sumber Getaran")

    col_p = st.columns(3)
    L2  = col_p[0].slider("Panjang kabel L (km)", 1.0, 10.0, 5.0, 0.1, key="L2")
    ns2 = col_p[1].selectbox("Jumlah splice", [5, 6, 7], index=1, key="ns2")
    nk2 = col_p[2].selectbox("Jumlah konektor", [0, 2, 4, 6, 8, 10, 12, 14], index=5, key="nk2")

    reds, bers_log, labels = [], [], []
    for s in SUMBER_LIST:
        f = FREK_TENGAH[s]; a = AB_TENGAH[s]
        if USE_MODEL:
            r = prediksi_red(mdl_r, L2, ns2, nk2, f, a)
            _, bl = prediksi_ber(mdl_b, L2, ns2, nk2, f, a)
        else:
            r = AF*L2 + ns2*AS + nk2*AK + A_SPLITTER + a
            bl = -60 + 2*a
        reds.append(r)
        bers_log.append(bl)
        labels.append(s)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Perbandingan per Sumber Getaran (L={L2}km | ns={ns2} | nk={nk2})",
                 fontsize=13, fontweight='bold')

    bars1 = ax1.bar(labels, reds, color=WARNA, edgecolor='white', width=0.5)
    ax1.set_ylabel("Redaman Total (dB)")
    ax1.set_title("Redaman Total")
    ax1.axhline(28, color='red', ls='--', lw=1.5, label='Batas GPON 28 dB')
    ax1.legend(fontsize=9)
    for bar, val in zip(bars1, reds):
        ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
                 f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax1.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y')
    ax1.set_ylim(0, max(reds)*1.15)

    bars2 = ax2.bar(labels, bers_log, color=WARNA, edgecolor='white', width=0.5)
    ax2.set_ylabel("BER (log₁₀)")
    ax2.set_title("BER log₁₀ (semakin negatif = semakin baik)")
    ax2.axhline(-9, color='red', ls='--', lw=1.5, label='Batas BER 10⁻⁹')
    ax2.legend(fontsize=9)
    for bar, val in zip(bars2, bers_log):
        ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()-1,
                 f'{val:.1f}', ha='center', va='top', fontsize=9, fontweight='bold', color='white')
    ax2.set_xticklabels(labels, rotation=15, ha='right', fontsize=9)
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Delta vs baseline
    st.markdown("#### Δ Redaman dan Δ BER vs Baseline (Tanpa Getaran)")
    red_base2 = reds[0]
    ber_base2 = bers_log[0]
    delta_data = []
    for i, s in enumerate(SUMBER_LIST[1:], 1):
        delta_data.append({
            'Sumber Getaran': s,
            'Frekuensi Tengah (Hz)': FREK_TENGAH[s],
            'αb (dB)': AB_TENGAH[s],
            'Redaman (dB)': round(reds[i], 4),
            'Δ Redaman (dB)': round(reds[i] - red_base2, 4),
            'BER log₁₀': round(bers_log[i], 2),
            'Δ BER (log₁₀)': round(bers_log[i] - ber_base2, 2),
        })
    st.dataframe(pd.DataFrame(delta_data), hide_index=True, use_container_width=True)

# ══════════════════════════════════════════
# TAB 3 — TABEL SEMUA SKENARIO
# ══════════════════════════════════════════
with tab3:
    st.subheader("Tabel Prediksi Semua Skenario Link")
    st.caption("6 skenario link × 4 sumber getaran = 24 kombinasi")

    rows = []
    for sk in SKENARIO_LINKS:
        red_tanpa = prediksi_red(mdl_r, sk['L'], sk['ns'], sk['nk'], 0, 0) if USE_MODEL \
                    else AF*sk['L'] + sk['ns']*AS + sk['nk']*AK + A_SPLITTER
        _, ber_tanpa_log = (prediksi_ber(mdl_b, sk['L'], sk['ns'], sk['nk'], 0, 0) if USE_MODEL
                           else (10**-60, -60.0))

        for s in SUMBER_LIST:
            f = FREK_TENGAH[s]; a = AB_TENGAH[s]
            if USE_MODEL:
                r = prediksi_red(mdl_r, sk['L'], sk['ns'], sk['nk'], f, a)
                _, bl = prediksi_ber(mdl_b, sk['L'], sk['ns'], sk['nk'], f, a)
            else:
                r = AF*sk['L'] + sk['ns']*AS + sk['nk']*AK + A_SPLITTER + a
                bl = -60 + 2*a

            prx_val    = PTX - r
            margin_val = 28 - r
            delta_r    = round(r - red_tanpa, 4)

            if r > 28:
                status = "❌ Tidak Layak"
            elif margin_val <= 4:
                status = "⚠️ Marginal"
            else:
                status = "✅ Layak"

            rows.append({
                'Skenario Link'     : sk['label'],
                'Sumber Getaran'    : s,
                'Frekuensi (Hz)'    : f,
                'αb (dB)'           : a,
                'Redaman (dB)'      : round(r, 4),
                'Δ Redaman'         : f"{delta_r:+.4f}" if s != 'Tanpa Getaran' else '—',
                'BER (log₁₀)'       : round(bl, 2),
                'Prx (dBm)'         : round(prx_val, 4),
                'Margin (dB)'       : round(margin_val, 2),
                'Status'            : status,
            })

    df_tabel = pd.DataFrame(rows)

    # Filter
    col_f1, col_f2 = st.columns(2)
    filter_skenario = col_f1.multiselect("Filter skenario link", [sk['label'] for sk in SKENARIO_LINKS],
                                          default=[sk['label'] for sk in SKENARIO_LINKS])
    filter_sumber   = col_f2.multiselect("Filter sumber getaran", SUMBER_LIST, default=SUMBER_LIST)

    df_filtered = df_tabel[
        (df_tabel['Skenario Link'].isin(filter_skenario)) &
        (df_tabel['Sumber Getaran'].isin(filter_sumber))
    ]

    st.dataframe(df_filtered, hide_index=True, use_container_width=True, height=450)

    # Download
    csv = df_tabel.to_csv(index=False).encode('utf-8')
    st.download_button("⬇️ Download tabel sebagai CSV", csv,
                       "prediksi_semua_skenario.csv", "text/csv")

# ══════════════════════════════════════════
# TAB 4 — EKSPLORASI DATASET
# ══════════════════════════════════════════
with tab4:
    st.subheader("Eksplorasi Dataset Simulasi OptiSystem")

    if data_ok is not True:
        st.warning(f"Dataset tidak ditemukan: {data_ok}")
        st.info(f"Pastikan file CSV ada di:\n- {PATH_DENGAN}\n- {PATH_TANPA}")
    else:
        col_d1, col_d2, col_d3, col_d4 = st.columns(4)
        col_d1.metric("Dataset dengan getaran", f"{len(df_g)} baris")
        col_d2.metric("Dataset tanpa getaran", f"{len(df_t)} baris")
        col_d3.metric("Total data", f"{len(df_g)+len(df_t)} baris")
        col_d4.metric("Fitur input", "5 kolom")

        st.divider()
        pilih_col = st.selectbox("Pilih kolom untuk dilihat distribusinya",
                                  ['L_km', 'ns_splice', 'nk_konektor',
                                   'Frekuensi_Hz', 'ab_dB', 'Redaman_Total_dB', 'Min_BER'])

        fig2, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig2.suptitle(f"Distribusi {pilih_col}", fontsize=12, fontweight='bold')

        for ax, df, label, color in [
            (axes[0], df_g, "Dengan Getaran", "#1565C0"),
            (axes[1], df_t, "Tanpa Getaran",  "#2E7D32"),
        ]:
            vals = df[pilih_col].values
            ax.hist(vals, bins=25, color=color, edgecolor='white', alpha=0.85)
            ax.axvline(vals.mean(), color='red', ls='--', lw=1.5,
                       label=f'Mean={vals.mean():.3f}')
            ax.set_title(label); ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

        st.markdown("#### Statistik Deskriptif")
        cols_show = ['L_km','ns_splice','nk_konektor','Frekuensi_Hz','ab_dB','Redaman_Total_dB']
        tab_a, tab_b = st.tabs(["Dengan Getaran", "Tanpa Getaran"])
        with tab_a:
            st.dataframe(df_g[cols_show].describe().round(4), use_container_width=True)
        with tab_b:
            st.dataframe(df_t[cols_show].describe().round(4), use_container_width=True)

# ─────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────
st.divider()
st.caption("Dashboard Prediksi ANN · Tugas Akhir Achmad Fahmi Muhajir · Model FNN ReLU + Adam")
