import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from housing import (CAT, FEATURES, LABEL, TARGET, ZONE, dataset, money, number, parse_csv,
                     predict)
from train import SEED, ROOT

TEAL, BLUE, GOLD = "#087566", "#305D86", "#D98541"
st.set_page_config(page_title="California Housing · Kelompok 14", page_icon="🏡", layout="wide")
st.html("""
<style>
[data-testid=stMainBlockContainer] {max-width:1230px;padding-top:3.7rem;padding-bottom:2.5rem}
[data-testid=stMetric] {background:white;border:1px solid #d9e5e2;padding:14px 17px;border-radius:14px}
[data-testid=stMetricValue] {font-size:clamp(19px,2vw,27px);font-weight:680;letter-spacing:-.6px}
[data-testid=stVerticalBlockBorderWrapper] {background:white}
[data-testid=stSidebarNav] {padding-top:1.2rem}
.hero {background:linear-gradient(115deg,#103741,#105650);color:white;border-radius:20px;
padding:clamp(21px,3vw,42px);margin:0 0 6px}
.kicker,.eyebrow {font-size:12px;font-weight:700;letter-spacing:1.65px;color:#9fe6cf;text-transform:uppercase}
.eyebrow {color:#087566}
.hero h1 {font-size:clamp(32px,4vw,52px);color:white;letter-spacing:-1.8px;line-height:1.07;padding:12px 0;margin:0}
.hero p {color:#e5f2ee;max-width:630px;margin:0;font-size:16px}
h1,h2,h3 {letter-spacing:-.65px}
[data-testid=stSidebar] a[aria-current=page] {font-weight:bold;color:#076e5e}
[data-testid=stMetricValue] > div, [data-testid=stMetricLabel] p {white-space:normal!important}
@media (max-width:1160px) {
  [data-testid=stMain] [data-testid=stHorizontalBlock] {flex-wrap:wrap!important}
  [data-testid=stMain] [data-testid=stColumn] {width:100%!important;flex:1 1 100%!important}
  [data-testid=stMain] [data-testid=stColumn]:has([data-testid=stMetric]) {
     flex:1 1 calc(50% - 1rem)!important; min-width:144px!important}
}
</style>
""")
try:
    df, report, folds = dataset()
except (ValueError, OSError) as err:
    st.error(f"Data aplikasi tidak dapat dimuat. {err}")
    st.stop()

ranking = folds.groupby("model")[["RMSE", "MAE", "R2"]].mean()
spatial = ranking.loc["Spasial"]
scores = pd.DataFrame(json.loads((ROOT / "colab.json").read_text())).T.sort_values("RMSE")
best = scores.iloc[0]


def heading(section, title, intro):
    st.html(f'<div class="eyebrow">{section}</div>')
    st.title(title)
    st.write(intro)


def stats(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value)


def chart(obj, height=285):
    st.altair_chart(obj.properties(height=height).configure_view(stroke=None)
                     .configure_axis(gridColor="#e1eae7", domain=False, tickSize=0,
                                     labelPadding=7, titlePadding=10),
                     theme=None, width="stretch")


def map_view(frame, clusters=False):
    sample = frame.sample(min(len(frame), 4500), random_state=SEED).copy()
    if clusters:
        dist = sample[["longitude", "latitude"]].to_numpy()[:, None] - np.array(report["centers"])
        sample["Klaster"] = np.square(dist).sum(axis=2).argmin(axis=1) + 1
        color = alt.Color("Klaster:N", scale=alt.Scale(scheme="tableau10"))
    else:
        color = alt.Color(TARGET + ":Q", scale=alt.Scale(scheme="viridis", domain=[15000, 500001]),
                          legend=alt.Legend(title="US$", format="~s", orient="bottom"))
    layer = alt.Chart(sample).mark_circle(size=23, opacity=.79).encode(
        x=alt.X("longitude:Q", title="Bujur", scale=alt.Scale(domain=[-125, -114])),
        y=alt.Y("latitude:Q", title="Lintang", scale=alt.Scale(domain=[32, 42.5])),
        color=color,
        tooltip=[alt.Tooltip(TARGET + ":Q", title="Nilai median", format="$,.0f"),
                 alt.Tooltip(CAT + ":N", title="Lokasi"), "longitude", "latitude"])
    chart(layer.interactive(), 305)
    st.caption(f"Menampilkan {number(len(sample))} wilayah. Geser atau perbesar untuk melihat detail.")


def home():
    st.html("""<section class="hero"><div class="kicker">Kelompok 14 &nbsp; / &nbsp; Sensus 1990</div>
    <h1>California Housing</h1><p>Di wilayah mana nilai rumah cenderung lebih tinggi?
    Telusuri pola di sepanjang pesisir California dan uji prediksi untuk sebuah wilayah sensus.</p></section>""")
    stats([("Wilayah sensus", number(len(df))), ("Median seluruh data", money(df[TARGET].median())),
           ("RMSE terendah", money(best.RMSE)), ("R² validasi acak", number(best.R2, 5))])
    left, right = st.columns([1.25, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("Nilai rumah per wilayah")
        map_view(df)
    with right, st.container(border=True):
        st.subheader("Seberapa akurat modelnya?")
        st.write("**HistGradientBoosting** menghasilkan RMSE terendah dari enam model dalam validasi silang lima lipatan.")
        comparison = pd.DataFrame({"Validasi": ["Acak", "Spasial"], "R2": [best.R2, spatial.R2]})
        bars = alt.Chart(comparison).encode(
            x=alt.X("R2:Q", scale=alt.Scale(domain=[0, 1]), axis=None),
            y=alt.Y("Validasi:N", title=None, sort=None))
        chart(bars.mark_bar(size=21, cornerRadiusEnd=5).encode(
            color=alt.Color("Validasi:N", scale=alt.Scale(range=[TEAL, GOLD]), legend=None))
            + bars.mark_text(align="left", dx=6, fontWeight=700).encode(text=alt.Text("R2:Q", format=".3f")), 78)
        st.write("R² turun ketika lokasi uji dipisahkan dari wilayah latih. Prediksi di wilayah baru perlu diuji kembali.")
        st.button("Coba prediksi wilayah", icon=":material/arrow_forward:", type="primary",
                  on_click=None, key="to_predict", width="stretch")
        if st.session_state.get("to_predict"):
            st.switch_page(pages["predict"])
        st.caption("Nilai dalam dolar AS tahun 1990. Satu baris merepresentasikan satu wilayah, bukan satu unit rumah.")


def exploration():
    heading("01  /  Eksplorasi", "Pola nilai rumah", "Pilih kategori lokasi dan rentang usia rumah untuk membandingkan wilayah.")
    c, d = st.columns(2)
    region = c.selectbox("Kedekatan dengan laut", ["Semua", *ZONE], format_func=lambda z: ZONE.get(z, z))
    ages = d.slider("Usia median rumah (tahun)", 1, 52, (1, 52))
    part = df[df.housing_median_age.between(*ages)]
    if region != "Semua":
        part = part[part[CAT] == region]
    if part.empty:
        st.warning("Tidak ada wilayah pada filter ini. Perlebar rentang usia.")
        return
    stats([("Wilayah", number(len(part))), ("Nilai median", money(part[TARGET].median())),
           ("Kamar tidur kosong", number(part.total_bedrooms.isna().sum())),
           ("Duplikat", number(part.duplicated().sum()))])
    a, b, c, d = st.tabs(["Distribusi", "Korelasi", "Peta & klaster", "Tabel data"])
    with a:
        field = st.selectbox("Variabel", [TARGET, *FEATURES[:-1]], format_func=LABEL.get)
        nonempty = part[field].dropna()
        if nonempty.empty:
            st.info("Seluruh nilai variabel pada filter ini kosong.")
        else:
            counts, edges = np.histogram(nonempty, bins=min(32, nonempty.nunique()))
            hist = pd.DataFrame({"Dari": edges[:-1], "Sampai": edges[1:], "Jumlah": counts})
            chart(alt.Chart(hist).mark_bar(color=TEAL).encode(
                x=alt.X("Dari:Q", bin="binned", title=LABEL[field], scale=alt.Scale(zero=False)),
                x2="Sampai:Q", y="Jumlah:Q", tooltip=["Dari", "Sampai", "Jumlah"]))
            st.caption(f"Rata-rata {number(nonempty.mean(), 2)} · Median {number(nonempty.median(), 2)} · "
                       f"Nilai kosong {number(part[field].isna().sum())}")
        st.write("Terdapat 965 wilayah dengan nilai tercatat US$500.001 pada data penuh. Batas pencatatan ini membuat perbedaan antarwilayah mahal sulit terlihat.")
    with b:
        corr = part.corr(numeric_only=True)[TARGET].drop(TARGET).dropna().sort_values()
        if len(corr) and len(part) >= 3:
            tab = pd.DataFrame({"Fitur": corr.index.map(LABEL), "Korelasi": corr.values})
            chart(alt.Chart(tab).mark_bar().encode(
                y=alt.Y("Fitur:N", sort="-x", title=None),
                x=alt.X("Korelasi:Q", scale=alt.Scale(domain=[-1, 1]), title="Korelasi Pearson dengan nilai rumah"),
                color=alt.condition(alt.datum.Korelasi > 0, alt.value(TEAL), alt.value(GOLD)),
                tooltip=["Fitur", "Korelasi"]))
            st.caption("Korelasi menunjukkan hubungan linear. Korelasi tidak membuktikan sebab akibat.")
        else:
            st.info("Pilih lebih banyak wilayah dengan nilai berbeda.")
    with c:
        clusters = st.toggle("Kelompokkan lokasi dengan K-Means")
        map_view(part, clusters)
        if clusters:
            st.write(f"Enam pusat klaster dipelajari dari koordinat data latih. Skor silhouette pada sampel 2.000 wilayah latih adalah {number(report['silhouette'], 3)}. Jarak dihitung dalam derajat sehingga hanya cocok untuk eksplorasi.")
    with d:
        st.dataframe(part, hide_index=True, width="stretch")
        st.download_button("Unduh data hasil filter", part.to_csv(index=False), "wilayah.csv", "text/csv")
        st.dataframe(part.describe().T, width="stretch")
    with st.expander("Kamus sembilan prediktor dan satu target"):
        st.table(pd.DataFrame({"Kolom": LABEL.keys(), "Makna": LABEL.values()}).set_index("Kolom"))
        st.write("Pendapatan median memakai skala asli data. Ruangan, kamar tidur, penduduk dan rumah tangga merupakan jumlah per wilayah.")


def table_scores(frame):
    st.dataframe(frame.rename(columns={"R2": "R²", "train": "R² latih"}).style.format(
        lambda value: number(value, 5 if abs(value) <= 1 else 2)), width="stretch")


def processing():
    heading("02  /  Persiapan", "Dari data mentah ke model",
            "Pemilahan 80/20 memakai seed 42 dan menjaga proporsi baris dengan data kamar tidur kosong.")
    tr, te = train_test_split(df, test_size=.2, random_state=SEED, stratify=df.total_bedrooms.isna())
    stats([("Data latih", number(len(tr))), ("Data uji", number(len(te))),
           ("Median kamar tidur latih", number(tr.total_bedrooms.median()))])
    a, b, c = st.tabs(["Prapemrosesan", "PCA", "Optimasi Random Forest"])
    with a:
        st.subheader("Mencegah kebocoran data")
        st.write("Pisahkan target sebelum transformasi. Dalam setiap lipatan validasi, pipeline mempelajari median dan skala dari bagian latih saja.")
        st.table(pd.DataFrame({
            "Tahap": ["Imputasi", "Standardisasi", "One-hot encoding"],
            "Masukan": ["166 kosong di latih, 41 di uji", "8 kolom numerik", "5 kategori lokasi"],
            "Keluaran": ["Nilai kosong diganti median latih", "Rata-rata 0 dan simpangan baku 1 di latih",
                         "4 indikator dengan <1H OCEAN sebagai acuan"]}).set_index("Tahap"))
        st.caption("Median 434 berlaku pada pembagian 80/20. Model untuk prediksi belajar kembali dari semua baris.")
        with st.expander("Mengapa nilai tinggi dipertahankan?"):
            st.write("Pada wilayah dengan median nilai rumah minimal 450.000 USD, MAE turun dari 142.883,34 USD menjadi 82.855,29 USD ketika wilayah mahal tetap diikutkan dalam pelatihan.")
    with b:
        ratios = np.cumsum(report["ratios"]) * 100
        k = report["components"]
        st.subheader(f"{k} komponen mempertahankan {number(ratios[k-1], 3)}% variansi")
        line = alt.Chart(pd.DataFrame({"Komponen": range(1, 13), "Variansi": ratios})).mark_line(
            point=True, color=TEAL).encode(x="Komponen:O",
            y=alt.Y("Variansi:Q", title="Variansi kumulatif (%)", scale=alt.Scale(domain=[0, 100])),
            tooltip=["Komponen", alt.Tooltip("Variansi:Q", format=".3f")])
        chart(line + alt.Chart(pd.DataFrame({"y": [95]})).mark_rule(
            color=GOLD, strokeDash=[6, 4]).encode(y="y:Q"), 230)
        st.write("Pada uji Colab, RMSE Random Forest naik dari **50.007,88 USD** menjadi **64.988,51 USD** setelah PCA. Model utama mempertahankan 12 fitur karena lebih akurat.")
        st.caption("Garis putus-putus menandai ambang 95%. Hanya delapan fitur numerik yang distandardisasi. Empat indikator lokasi tetap biner.")
    with c:
        st.subheader("Enam konfigurasi, tiga lipatan internal")
        st.write("RandomizedSearchCV memilih kombinasi dengan RMSE terendah pada data latih. Tabel berikut memakai 4.128 wilayah uji yang sama.")
        table_scores(pd.DataFrame(report["split"]).T.loc[["Random Forest", "Setelah optimasi"]])
        st.write("RMSE turun sekitar 158,39 USD, sedangkan MAE naik 96,63 USD. Perubahan ini menunjukkan bahwa optimasi satu metrik dapat memperburuk metrik lain.")
        st.json({k.replace("reg__", ""): v for k, v in report["params"].items()})


def evaluation():
    heading("03  /  Evaluasi", "Perbandingan enam model",
            "Skor utama berasal dari Master Notebook di Colab. Setiap model memakai lima lipatan acak yang sama.")
    metric = st.radio("Urutkan menurut", ["RMSE", "MAE", "R2"], horizontal=True,
                      format_func=lambda v: "R²" if v == "R2" else v)
    order = scores.sort_values(metric, ascending=metric != "R2")
    st.subheader(f"{order.index[0]} unggul pada {('R²' if metric == 'R2' else metric)}")
    tab = order.rename_axis("Model").reset_index()
    chart(alt.Chart(tab).mark_bar(cornerRadiusEnd=5, size=24).encode(
        x=alt.X(metric + ":Q", title="R²" if metric == "R2" else metric + " (US$)"),
        y=alt.Y("Model:N", sort=order.index.tolist(), title=None),
        color=alt.condition(alt.datum.Model == order.index[0], alt.value(TEAL), alt.value("#a9cfc9")),
        tooltip=["Model", "RMSE", "MAE", "R2"]), 225)
    table_scores(order[["MAE", "RMSE", "R2"]])
    st.write("MAE mengukur rata-rata selisih absolut. RMSE memberi bobot lebih besar pada kesalahan besar. Keduanya lebih baik jika lebih kecil. R² lebih baik jika lebih tinggi.")
    st.subheader("Ketika model berpindah wilayah")
    table_scores(pd.DataFrame([best, spatial], index=["KFold acak", "GroupKFold spasial"])[["MAE", "RMSE", "R2"]])
    st.write("HistGradientBoosting dan Random Forest memenuhi sasaran R² di atas 0,80 dan MAE di bawah US$35.000 pada pembagian acak. HistGradientBoosting gagal memenuhi keduanya ketika kotak geografis satu derajat dipisahkan antarlipatan.")
    with st.expander("Reproduksi lokal dan skor tiap lipatan"):
        st.write("Pengujian internal ini menggunakan data yang juga dipakai saat eksplorasi. Perbedaan numerik antarlingkungan dapat memengaruhi hasil. Tabel ini dihitung ulang oleh train.py.")
        table_scores(ranking)
        st.caption(f"Selisih absolut RMSE SVR terhadap Colab adalah US$ {number(abs(scores.loc['SVR','RMSE'] - ranking.loc['SVR','RMSE']), 2)}.")
        st.download_button("Unduh skor tiap lipatan", folds.to_csv(index=False), "validasi.csv", "text/csv")
    with st.expander("Eksperimen tambahan Bab 4 dan 7"):
        st.write("Decision Tree dengan kedalaman maksimum 10 diuji sebagai pembanding pada pembagian 80/20. Skor ini terpisah dari validasi silang enam model.")
        table_scores(pd.DataFrame(report["split"]).T.loc[["Decision Tree", report["winner"]]])
        st.write(f"Gaussian Naïve Bayes menjawab pertanyaan klasifikasi terpisah. Apakah nilai rumah melebihi median latih {money(report['threshold'])}? F1 kelas di atas median adalah **{number(report['f1'], 3)}**.")
        st.table(pd.DataFrame(report["matrix"], index=["Aktual ≤ median", "Aktual > median"],
                              columns=["Prediksi ≤ median", "Prediksi > median"]))
        st.caption("Klasifikasi ini tidak menentukan nilai dolar atau peringkat model regresi.")


def single():
    heading("04  /  Prediksi", "Estimasi satu wilayah",
            "Gunakan contoh sensus atau ubah sembilan masukan. Jumlah ruangan dan penduduk dihitung untuk seluruh wilayah.")
    choices = {"Contoh laporan · 9695": 9695, "Dekat teluk · 0": 0,
               "Pedalaman": int(df.index[df[CAT] == "INLAND"][0])}
    label = st.selectbox("Mulai dari", list(choices))
    index = choices[label]
    example = df.loc[index]
    record = {}
    with st.form(f"wilayah_{index}"):
        cols = st.columns(3)
        for i, key in enumerate(FEATURES[:-1]):
            as_float = key in ["longitude", "latitude", "median_income"]
            dtype = float if as_float else int
            params = dict(step=.01, format="%.4f") if as_float else dict(step=1)
            record[key] = cols[i % 3].number_input(LABEL[key], dtype(df[key].min()),
                            dtype(df[key].max()), dtype(example[key]), **params)
        record[CAT] = cols[2].selectbox("Lokasi terhadap laut", list(ZONE),
                          index=list(ZONE).index(example[CAT]), format_func=ZONE.get)
        st.caption("Pendapatan memakai skala dataset, misalnya 2,8542. Koordinat dibatasi rentang sensus California.")
        submit = st.form_submit_button("Hitung estimasi", type="primary")
    if submit:
        try:
            result = predict(pd.DataFrame([record]), df, report)
        except (ValueError, OSError) as err:
            st.error(str(err))
            return
        price = result.prediksi_usd.iloc[0]
        st.metric("Estimasi median nilai rumah tahun 1990", f"US$ {number(price, 2)}")
        st.write("Model akhir dilatih pada seluruh 20.640 baris. Hasil ini berlaku untuk skenario yang dikirim terakhir.")
        if index == 9695 and all(example[k] == v for k, v in record.items()):
            st.info(f"Nilai tercatat {number(example[TARGET])} USD. Contoh Colab memakai model yang hanya dilatih pada 80% data dan menghasilkan {number(report['demo'], 2)} USD. Model akhir di aplikasi sudah melihat baris ini.")
        st.download_button("Unduh estimasi", result.to_csv(index=False), "estimasi.csv",
                           "text/csv", on_click="ignore")


def batch():
    heading("05  /  Prediksi", "Prediksi massal dengan CSV",
            "Gunakan sembilan kolom templat. Hapus target dan ID. Kolom total_bedrooms boleh kosong.")
    sample = df.loc[:9, FEATURES].to_csv(index=False)
    st.download_button("Unduh templat 10 wilayah", sample, "contoh.csv", "text/csv")
    st.caption("CSV UTF-8 dengan pemisah koma dan titik desimal. Maksimum 2 MB atau 5.000 baris. Hanya gunakan data agregat tanpa informasi pribadi.")
    demo = st.checkbox("Coba dengan data templat")
    upload = None if demo else st.file_uploader("Pilih CSV", type="csv")
    if not demo and upload is None:
        return
    try:
        values = parse_csv(sample.encode() if demo else upload.getvalue(), df)
        result = predict(values, df, report)
    except (ValueError, OSError) as err:
        st.error(str(err))
        return
    stats([("Wilayah", number(len(result))), ("Median prediksi", money(result.prediksi_usd.median()))])
    st.dataframe(result, hide_index=True, width="stretch")
    st.download_button("Unduh seluruh hasil", result.to_csv(index=False), "prediksi.csv", "text/csv")


def about():
    heading("06  /  Dokumentasi", "Tentang proyek", "Praktikum Machine Learning · Kelompok 14 · Universitas Pamulang")
    st.write("Target adalah median nilai rumah pada wilayah sensus California tahun 1990. Model ini dibuat untuk pembelajaran dan tidak menaksir harga pasar saat ini.")
    st.subheader("Penerapan Bab 3–7")
    st.table(pd.DataFrame({"Bab": ["3 · SVM", "4 · Decision Tree", "5 · Random Forest", "6 · K-Means", "7 · Naïve Bayes"],
        "Implementasi": ["SVR dengan standardisasi target per lipatan", "Regresi pohon sebagai pembanding 80/20",
        "Optimasi dan uji PCA", "Enam klaster lokasi dan skor silhouette", "Klasifikasi tambahan di atas median latih"]}).set_index("Bab"))
    st.write("Buku acuan — Abu Tholib, Implementasi Machine Learning Berbasis Web dengan Framework Streamlit. Alur aplikasi mengikuti persiapan data, pemodelan, evaluasi, penyimpanan model, dan prediksi.")
    st.markdown("[Dataset California Housing dari repositori pendamping Aurélien Géron](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) · [Kode aplikasi](https://github.com/ilhammuarif/california-housing-k14)")
    st.caption("Inspirasi antarmuka dari aplikasi Streamlit Telco Churn dan WDBC. Model dan analisis menggunakan data California Housing.")


pages = {
    "home": st.Page(home, title="Beranda", icon=":material/home:", default=True),
    "eda": st.Page(exploration, title="Data & EDA", icon=":material/explore:", url_path="eda"),
    "prep": st.Page(processing, title="Prapemrosesan & PCA", icon=":material/tune:", url_path="persiapan"),
    "metrics": st.Page(evaluation, title="Evaluasi model", icon=":material/bar_chart:", url_path="evaluasi"),
    "predict": st.Page(single, title="Satu wilayah", icon=":material/house:", url_path="prediksi"),
    "batch": st.Page(batch, title="Banyak wilayah", icon=":material/table_view:", url_path="csv"),
    "about": st.Page(about, title="Tentang proyek", icon=":material/info:", url_path="tentang"),
}
current = st.navigation({"California Housing": [pages["home"], pages["eda"]],
                         "Eksperimen": [pages["prep"], pages["metrics"]],
                         "Prediksi": [pages["predict"], pages["batch"]],
                         "Dokumentasi": [pages["about"]]}, expanded=True)
with st.sidebar:
    st.caption("Kelompok 14  ·  Teknik Informatika  \nUniversitas Pamulang")
current.run()
