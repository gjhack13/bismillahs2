import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

# ==================== KONFIGURASI HALAMAN ====================
st.set_page_config(
    page_title="Explainable Capacity Forecasting Dashboard",
    page_icon="🖥️",
    layout="wide"
)

st.title("Explainable Capacity Forecasting & Right-Sizing Dashboard")
st.markdown("**Framework: GMM Clustering + XGBoost + SHAP Explainability**")
st.markdown("Infrastruktur VMware vSAN | Proyeksi 180 Hari ke Depan")
st.write("---")

# ==================== SIDEBAR ====================
st.sidebar.header("📁 Unggah Data Prediksi")
uploaded_file = st.sidebar.file_uploader(
    "Unggah file hasil prediksi 180 hari:",
    type=["csv", "xlsx"]
)

st.sidebar.markdown("---")
st.sidebar.header("🧭 Navigasi")
page = st.sidebar.radio(
    "Pilih Halaman:",
    [
        "1. Prediksi Kapasitas",
        "2. Visualisasi GMM Clustering",
        "3. Visualisasi XGBoost",
        "4. Interpretasi SHAP",
        "5. Rekomendasi Right-Sizing"
    ]
)

# ==================== LOAD DATA ====================
def load_data(file):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)

        column_mapping = {
            'Tanggal': 'Tanggal',
            'Write_IOPS': 'Write_IOPS', 'Write IOPS': 'Write_IOPS',
            'CPU_Usage': 'CPU_Usage', 'CPU Usage (%)': 'CPU_Usage',
            'Memory_Usage': 'Memory_Usage', 'Memory Usage (%)': 'Memory_Usage',
            'Resource_Score': 'Resource_Score', 'Resource Score': 'Resource_Score'
        }
        df = df.rename(columns=column_mapping)
        df['Tanggal'] = pd.to_datetime(df['Tanggal'])
        return df
    except Exception as e:
        st.error(f"Gagal memproses file: {e}")
        return None

if uploaded_file is not None:
    df_forecast = load_data(uploaded_file)
else:
    try:
        df_forecast = pd.read_csv('forecast_180_days_daily.csv')
        df_forecast['Tanggal'] = pd.to_datetime(df_forecast['Tanggal'])
        st.sidebar.info("Menggunakan data default forecast_180_days_daily.csv")
    except:
        df_forecast = None

# ==================== HALAMAN 1: PREDIKSI KAPASITAS ====================
if page == "1. Prediksi Kapasitas":
    st.header("📈 Prediksi Kapasitas 180 Hari ke Depan")

    if df_forecast is not None:
        cpu_avg = df_forecast['CPU_Usage'].mean()
        mem_avg = df_forecast['Memory_Usage'].mean()
        iops_avg = df_forecast['Write_IOPS'].mean()
        score_avg = df_forecast['Resource_Score'].mean()

        col1, col2, col3, col4 = st.columns(4)

        # CPU
        if cpu_avg >= 70:
            col1.metric("Rata-rata CPU Usage", f"{cpu_avg:.2f}%", delta="Perlu Perhatian", delta_color="inverse")
        elif cpu_avg >= 50:
            col1.metric("Rata-rata CPU Usage", f"{cpu_avg:.2f}%", delta="Perlu Monitoring", delta_color="off")
        else:
            col1.metric("Rata-rata CPU Usage", f"{cpu_avg:.2f}%", delta="Aman", delta_color="normal")

        # Memory
        if mem_avg >= 80:
            col2.metric("Rata-rata Memory Usage", f"{mem_avg:.2f}%", delta="Perlu Perhatian", delta_color="inverse")
        elif mem_avg >= 70:
            col2.metric("Rata-rata Memory Usage", f"{mem_avg:.2f}%", delta="Perlu Monitoring", delta_color="off")
        else:
            col2.metric("Rata-rata Memory Usage", f"{mem_avg:.2f}%", delta="Aman", delta_color="normal")

        # Write IOPS
        if iops_avg >= 5000:
            col3.metric("Rata-rata Write IOPS", f"{iops_avg:.0f}", delta="Perlu Perhatian", delta_color="inverse")
        elif iops_avg >= 3000:
            col3.metric("Rata-rata Write IOPS", f"{iops_avg:.0f}", delta="Perlu Monitoring", delta_color="off")
        else:
            col3.metric("Rata-rata Write IOPS", f"{iops_avg:.0f}", delta="Stabil", delta_color="normal")

        # Resource Score
        if score_avg >= 70:
            col4.metric("Rata-rata Resource Score", f"{score_avg:.0f}", delta="Perlu Perhatian", delta_color="inverse")
        elif score_avg >= 50:
            col4.metric("Rata-rata Resource Score", f"{score_avg:.0f}", delta="Perlu Monitoring", delta_color="off")
        else:
            col4.metric("Rata-rata Resource Score", f"{score_avg:.0f}", delta="Aman", delta_color="normal")

        st.write("---")

        metric = st.selectbox(
            "Pilih Metrik:",
            ["CPU_Usage", "Memory_Usage", "Write_IOPS", "Resource_Score"]
        )

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_forecast['Tanggal'],
            y=df_forecast[metric],
            mode='lines',
            name='Prediksi',
            line=dict(width=2)
        ))
        fig.update_layout(
            title=f"Proyeksi {metric}",
            xaxis_title="Tanggal",
            yaxis_title=metric,
            template="plotly_white",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("📅 Ringkasan Prediksi per Bulan")
        df_forecast['Bulan'] = df_forecast['Tanggal'].dt.to_period('M').astype(str)
        monthly = df_forecast.groupby('Bulan').agg({
            'CPU_Usage': 'mean',
            'Memory_Usage': 'mean',
            'Write_IOPS': 'mean',
            'Resource_Score': 'mean'
        }).round(2)
        st.dataframe(monthly, use_container_width=True)

    else:
        st.info("Silakan unggah file prediksi 180 hari di sidebar.")

# ==================== HALAMAN 2: VISUALISASI GMM CLUSTERING ====================
elif page == "2. Visualisasi GMM Clustering":
    st.header("🔵 Visualisasi Hasil GMM Clustering (3D Interactive)")

    st.markdown("""
    Visualisasi ini menampilkan hasil pengelompokan pola *workload* menggunakan **Gaussian Mixture Model (GMM)**.
    Setiap titik merepresentasikan data metrik infrastruktur, dan warna menunjukkan cluster yang berbeda.
    """)

    # Data sintetis berdasarkan karakteristik cluster dari penelitian
    np.random.seed(42)
    n_samples = 300

    # Cluster 0 - Normal / Weekday
    c0 = pd.DataFrame({
        'CPU': np.random.normal(34.5, 4, n_samples),
        'Memory': np.random.normal(69.5, 3, n_samples),
        'Write_IOPS': np.random.normal(2680, 400, n_samples),
        'Cluster': 'Cluster 0'
    })

    # Cluster 1 - Weekend
    c1 = pd.DataFrame({
        'CPU': np.random.normal(34.2, 3.5, n_samples),
        'Memory': np.random.normal(69.5, 3, n_samples),
        'Write_IOPS': np.random.normal(2615, 350, n_samples),
        'Cluster': 'Cluster 1'
    })

    # Cluster 2 - High Load
    c2 = pd.DataFrame({
        'CPU': np.random.normal(49.0, 5, 80),
        'Memory': np.random.normal(74.7, 4, 80),
        'Write_IOPS': np.random.normal(6400, 600, 80),
        'Cluster': 'Cluster 2'
    })

    # Cluster 3 - Moderate
    c3 = pd.DataFrame({
        'CPU': np.random.normal(35.6, 4, n_samples),
        'Memory': np.random.normal(69.6, 3, n_samples),
        'Write_IOPS': np.random.normal(1990, 300, n_samples),
        'Cluster': 'Cluster 3'
    })

    df_cluster = pd.concat([c0, c1, c2, c3], ignore_index=True)

    fig_3d = px.scatter_3d(
        df_cluster,
        x='CPU',
        y='Memory',
        z='Write_IOPS',
        color='Cluster',
        title='3D Visualization of GMM Clustering Results',
        labels={
            'CPU': 'CPU Usage (%)',
            'Memory': 'Memory Usage (%)',
            'Write_IOPS': 'Write IOPS'
        },
        opacity=0.7
    )
    fig_3d.update_layout(height=650)
    st.plotly_chart(fig_3d, use_container_width=True)

    st.markdown("""
    ### Interpretasi Cluster:
    - **Cluster 0**: Pola workload normal (weekday)
    - **Cluster 1**: Pola weekend
    - **Cluster 2**: Beban tinggi (high load)
    - **Cluster 3**: Beban moderat
    """)

    st.caption("Catatan: Visualisasi menggunakan data ilustratif yang merepresentasikan karakteristik cluster hasil penelitian.")

# ==================== HALAMAN 3: VISUALISASI XGBOOST ====================
elif page == "3. Visualisasi XGBoost":
    st.header("🌳 Visualisasi Model XGBoost")

    st.markdown("""
    Halaman ini menampilkan pentingnya fitur dalam model **Hybrid XGBoost (Cluster as Feature)**
    berdasarkan hasil evaluasi penelitian.
    """)

    # Feature Importance (rata-rata dari hasil penelitian)
    fi_data = pd.DataFrame({
        'Feature': [
            'Prev Write IOPS', 'Avg Write IOPS 24H', 'Cluster',
            'CPU Usage (%)', 'Hour', 'Prev CPU (%)',
            'Prev Memory (%)', 'Memory Usage (%)', 'Weekend'
        ],
        'Importance': [320, 150, 105, 45, 40, 25, 18, 12, 5]
    }).sort_values('Importance', ascending=True)

    fig_fi = px.bar(
        fi_data,
        x='Importance',
        y='Feature',
        orientation='h',
        title='XGBoost Feature Importance (Hybrid Model)',
        color='Importance',
        color_continuous_scale='Teal'
    )
    fig_fi.update_layout(height=500)
    st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("""
### Mengapa Prev Write IOPS Paling Dominan?

Dari hasil Feature Importance model Hybrid XGBoost, fitur **Prev Write IOPS** secara konsisten memiliki pengaruh paling tinggi dibandingkan fitur lainnya. Hal ini terjadi karena beberapa alasan berikut:

1. **Sifat Time Series yang Kuat**
   Write IOPS memiliki ketergantungan temporal yang tinggi. Nilai aktivitas tulis pada suatu waktu sangat dipengaruhi oleh nilai pada waktu sebelumnya. Model XGBoost berhasil menangkap pola ini melalui fitur lag (`Prev Write IOPS` dan `Avg Write IOPS 24H`).

2. **Karakteristik Workload Storage vSAN**
   Pada infrastruktur VMware vSAN, beban tulis (Write IOPS) cenderung lebih fluktuatif dibandingkan CPU dan Memory. Karena itu, model lebih mengandalkan histori IOPS untuk menghasilkan prediksi yang akurat.

3. **Pengaruh terhadap Prediksi Keseluruhan**
   Dominasi fitur Write IOPS tidak hanya memengaruhi prediksi Write IOPS itu sendiri, tetapi juga berdampak pada **Resource Score**, karena Resource Score merupakan kombinasi dari beberapa metrik (termasuk IOPS). Oleh karena itu, akurasi prediksi Write IOPS berkontribusi besar terhadap kualitas prediksi kapasitas secara keseluruhan.

4. **Implikasi terhadap Penelitian**
   Temuan ini memperkuat justifikasi penggunaan pendekatan Hybrid. Hasil GMM Clustering (`Cluster`) juga muncul sebagai fitur penting, yang menunjukkan bahwa pengelompokan pola workload membantu model memahami perbedaan karakteristik beban (normal, weekend, high load). Kombinasi antara histori IOPS dan informasi cluster inilah yang membuat model lebih unggul dibandingkan pendekatan forecasting biasa.




**Pengaruh Write IOPS terhadap Penelitian**

Write IOPS memiliki pengaruh signifikan dalam penelitian ini karena:
1. Menjadi fitur dengan kontribusi tertinggi pada model XGBoost dan SHAP.
2. Membantu model menangkap ketergantungan temporal pada data storage vSAN.
3. Turut memengaruhi kualitas prediksi Resource Score.
4. Memperkuat temuan bahwa pendekatan Hybrid (GMM + XGBoost) mampu memanfaatkan pola workload yang berbeda.

Meskipun memiliki pengaruh besar terhadap model, nilai prediksi Write IOPS selama 180 hari ke depan relatif stabil, 
sehingga rekomendasi right-sizing tetap pada kategori Maintain.

""")

# ==================== HALAMAN 4: INTERPRETASI SHAP ====================
elif page == "4. Interpretasi SHAP":
    st.header("🔍 Interpretasi Model dengan SHAP")

    st.markdown("""
    ### Apa fungsi halaman ini?
    Halaman ini **bukan** menampilkan prediksi 180 hari ke depan.
    Prediksi 180 hari sudah ditampilkan di menu **Prediksi Kapasitas**.

    Halaman ini berfungsi untuk **menjelaskan** mengapa model XGBoost
    menghasilkan prediksi seperti itu. Dengan kata lain, SHAP menjawab pertanyaan:

    > "Fitur apa yang paling memengaruhi prediksi model?"
    """)

    st.info("""
    Analisis SHAP menunjukkan bahwa model Hybrid XGBoost dapat diinterpretasikan dengan baik pada seluruh target prediksi. 
Pada target Write IOPS dan Resource Score, fitur Cluster (hasil GMM) memiliki kontribusi yang signifikan bersama dengan fitur histori Write IOPS. 
Sementara pada target CPU Usage dan Memory Usage, prediksi didominasi oleh nilai historis fitur itu sendiri. 
Temuan ini membuktikan bahwa model memanfaatkan hasil clustering secara selektif dan mempelajari pola yang sesuai dengan karakteristik masing-masing metrik.
    """)

    st.info("""
**Cara Membaca Nilai pada Grafik SHAP**

Nilai yang ditampilkan adalah **Mean Absolute SHAP**. Semakin besar nilainya, semakin besar kontribusi fitur tersebut terhadap prediksi.

**Panduan kasar:**
- **Nilai tinggi** → Fitur benar-benar berkontribusi (digunakan model)
- **Nilai sangat kecil** (mendekati 0) → Fitur hampir tidak berpengaruh

**Contoh dari hasil penelitian:**
- Write IOPS: Prev Write IOPS (±500) → kontribusi sangat tinggi
- Resource Score: Prev Write IOPS (±150) → kontribusi tinggi
- CPU Usage: CPU Usage (±2,6) → kontribusi dominan pada skalanya
- Memory / fitur lain pada CPU: nilai < 0,1 → hampir tidak berkontribusi

Catatan: Besaran angka tidak bisa dibandingkan langsung antar target karena skala metrik berbeda (IOPS vs persentase).
""")

    shap_data = {
        "Write IOPS": {
            "Feature": ["Prev Write IOPS", "Avg Write IOPS 24H", "Cluster", "CPU Usage (%)", "Hour"],
            "Importance": [502.69, 229.59, 162.42, 71.22, 61.87]
        },
        "CPU Usage (%)": {
            "Feature": ["CPU Usage (%)", "Prev CPU (%)", "Prev Memory (%)", "Avg Write IOPS 24H", "Memory Usage (%)"],
            "Importance": [2.60, 0.41, 0.08, 0.04, 0.03]
        },
        "Memory Usage (%)": {
            "Feature": ["Memory Usage (%)", "Prev Memory (%)", "CPU Usage (%)", "Avg Write IOPS 24H", "Prev CPU (%)"],
            "Importance": [1.95, 0.32, 0.03, 0.01, 0.01]
        },
        "Resource Score": {
            "Feature": ["Prev Write IOPS", "Avg Write IOPS 24H", "Cluster", "CPU Usage (%)", "Hour"],
            "Importance": [150.83, 68.06, 49.32, 20.30, 18.30]
        }
    }

    selected_target = st.selectbox("Pilih Target Prediksi:", list(shap_data.keys()))
    df_shap = pd.DataFrame(shap_data[selected_target])

    fig_shap = px.bar(
        df_shap,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"SHAP Feature Importance - {selected_target}",
        color="Importance",
        color_continuous_scale="Blues"
    )
    fig_shap.update_layout(yaxis={'categoryorder': 'total ascending'}, height=450)
    st.plotly_chart(fig_shap, use_container_width=True)

    st.success("""
    **Kesimpulan SHAP:**
    - Munculnya fitur **Cluster** sebagai salah satu yang penting menunjukkan bahwa hasil GMM bermanfaat bagi model.
    - Write IOPS dan Resource Score sangat dipengaruhi oleh histori IOPS.
    - CPU dan Memory lebih bergantung pada nilai historisnya sendiri.

    **Pengaruh Write IOPS terhadap Penelitian**

Write IOPS memiliki pengaruh signifikan dalam penelitian ini karena:
1. Menjadi fitur dengan kontribusi tertinggi pada model XGBoost dan SHAP.
2. Membantu model menangkap ketergantungan temporal pada data storage vSAN.
3. Turut memengaruhi kualitas prediksi Resource Score.
4. Memperkuat temuan bahwa pendekatan Hybrid (GMM + XGBoost) mampu memanfaatkan pola workload yang berbeda.

Meskipun memiliki pengaruh besar terhadap model, nilai prediksi Write IOPS selama 180 hari ke depan relatif stabil, 
sehingga rekomendasi right-sizing tetap pada kategori Maintain.


    """)
    

# ==================== HALAMAN 5: REKOMENDASI RIGHT-SIZING ====================
elif page == "5. Rekomendasi Right-Sizing":
    st.header("📢 Rekomendasi Right-Sizing (Explainable)")

    st.markdown("""
    Rekomendasi disusun berdasarkan hasil prediksi Hybrid XGBoost (setelah revisi Resource Score)
    dan diperkuat dengan interpretasi SHAP.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔴 Memory Usage")
        st.error("""
        **Rekomendasi: Perlu Perhatian**

        - Prediksi Memory Usage stabil di kisaran **~78%** selama 180 hari ke depan.
        - Nilai ini relatif tinggi untuk lingkungan produksi.
        - SHAP menunjukkan prediksi sangat dipengaruhi oleh kondisi Memory saat ini dan sebelumnya.

        **Tindakan yang disarankan:**
        1. Investigasi kemungkinan memory leak.
        2. Pertimbangkan penambahan alokasi Memory jika tren tetap tinggi.
        3. Lakukan monitoring intensif.
        """)

    with col2:
        st.subheader("🟢 CPU Usage")
        st.success("""
        **Rekomendasi: Maintain (Aman)**

        - Prediksi CPU Usage stabil di kisaran **~39%**.
        - Masih jauh di bawah tingkat utilisasi tinggi.

        **Tindakan yang disarankan:**
        1. Tidak diperlukan scale-up dalam 6 bulan ke depan.
        2. Cukup lakukan monitoring rutin.
        """)

    st.write("---")

    st.subheader("🟡 Write IOPS & Resource Score")
    st.warning("""
    **Rekomendasi: Maintain dengan Monitoring**

    - Prediksi Write IOPS berada di kisaran **1.831 – 1.833**.
    - Fluktuasi selama 180 hari sangat kecil, sehingga dapat dikategorikan relatif stabil berdasarkan pola prediksi model.
    - Resource Score berada di kisaran **586**.
    - SHAP menunjukkan bahwa prediksi sangat dipengaruhi oleh **Prev Write IOPS**, **Avg Write IOPS 24H**, dan **Cluster**.

    **Kapan Write IOPS dianggap tidak stabil?**
    - Terdapat **tren peningkatan berkelanjutan** (contoh: naik dari ~1.800 menjadi >2.500 IOPS dalam beberapa bulan)
    - Terjadi **lonjakan tajam** sebesar 50% atau lebih dalam periode singkat
    - Nilai prediksi **mendekati atau melebihi** batas kemampuan kinerja storage yang telah ditetapkan
    - Fluktuasi sangat tinggi dan tidak berpola

    **Mengapa dikategorikan stabil?**  
Penilaian dilakukan secara **relatif** terhadap pola prediksi dan data historis, karena dalam penelitian ini belum ditetapkan ambang batas kritis (threshold) yang bersifat mutlak. Write IOPS mengukur kinerja operasi tulis, bukan kapasitas penyimpanan dalam byte. Selama beban operasi tulis diprediksi tetap stabil dan tidak menunjukkan kenaikan berkelanjutan, konfigurasi saat ini masih dianggap memadai.

**Catatan penting:**  
Tingginya feature importance Write IOPS pada model XGBoost dan SHAP menunjukkan bahwa fitur ini sangat berpengaruh terhadap cara model membuat prediksi, namun **tidak berarti** nilai IOPS-nya berada dalam kondisi kritis.
    **Tindakan yang disarankan:**
    1. Pertahankan konfigurasi storage saat ini.
    2. Tetap perhatikan perubahan pola Cluster (hasil GMM).
    3. Lakukan review berkala setiap akhir bulan.
    """)

    st.info("""
    **Catatan Transparansi:**
    Setiap rekomendasi dapat ditelusuri ke hasil prediksi model dan kontribusi fitur SHAP.
    """)

st.write("---")
st.subheader("💡 Fungsi Model Meskipun Tanpa Threshold Mutlak")

st.info("""
Meskipun dalam penelitian ini belum ditetapkan ambang batas kritis (threshold) yang bersifat mutlak, 
model Hybrid GMM-XGBoost + SHAP tetap memiliki fungsi yang jelas, yaitu:

1. **Memberikan visibilitas ke depan**  
   Model memprediksi tren kapasitas hingga 180 hari ke depan sehingga tim infrastruktur tidak hanya bereaksi setelah masalah terjadi.

2. **Mendeteksi perubahan pola**  
   Jika muncul tren peningkatan yang tidak biasa, hasil prediksi dapat menjadi sinyal dini untuk investigasi lebih lanjut.

3. **Mendukung keputusan proaktif**  
   Rekomendasi right-sizing disusun berdasarkan pola prediksi, bukan hanya berdasarkan kondisi saat ini.

4. **Menyediakan explainability**  
   Melalui SHAP, setiap prediksi dapat dijelaskan faktor-faktor yang memengaruhinya, sehingga lebih transparan dan dapat dipertanggungjawabkan.

5. **Mengurangi ketergantungan pada pendekatan reaktif**  
   Model membantu beralih dari pengelolaan kapasitas yang bersifat manual dan rule-based menjadi lebih terarah.

Penetapan threshold formal dapat dilakukan pada tahap implementasi selanjutnya dengan mengacu pada spesifikasi teknis infrastruktur yang digunakan.
""")
