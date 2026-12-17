from base64 import b64encode
import json
import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from housing import (CAT, FEATURES, LABEL, TARGET, ZONE, dataset, money, number, parse_csv,
                     predict)
from train import SEED, ROOT

TEAL, GOLD = "#087566", "#D98541"
st.set_page_config(page_title="California Housing · Kelompok 14", page_icon="🏡", layout="wide")
st.html(ROOT / "style.css")
MEMBERS = (("IM", "Ilham Mu'arif", "241011401801"), ("NS", "Nacodeus Sipahutar", "241011403091"))
LECTURER = "Farizi Ilham S.Kom., M.Kom."
BRAND = """<div class="brand"><span class="mark" aria-hidden="true"></span>
<div>California Housing<small>Machine Learning · Kelompok 14</small></div></div>"""


def team(*, sidebar=False):
    people = "".join(
        f'<div class="person"><span class="avatar" aria-hidden="true">{initials}</span>'
        f'<div><strong>{name}</strong><small>NIM {nim}</small></div></div>'
        for initials, name, nim in MEMBERS
    )
    if sidebar:
        return f"""<section class="campus" aria-label="Anggota Kelompok 14">
            <strong>Kelompok 14 · 05TPLE012</strong>
            <div class="members">{people}</div>
            <div class="lecturer"><small>Dosen pengampu</small><strong>{LECTURER}</strong></div>
            <small>Teknik Informatika<br>Universitas Pamulang</small></section>"""
    return f"""<section class="team" aria-label="Anggota Kelompok 14">
        <div class="credit"><div><strong>Kelompok 14</strong><small>Kelas 05TPLE012</small></div></div>
        {people}</section>"""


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
    st.html(f"""<header class="page-title"><div class="eyebrow">{section}</div>
        <h1>{title}</h1><p>{intro}</p></header>""")


def stats(items):
    for col, (name, value) in zip(st.columns(len(items)), items):
        col.metric(name, value)


def chart(obj, height=285):
    st.altair_chart(obj.properties(height=height).configure_view(stroke=None)
                     .configure_axis(gridColor="#e1eae7", domain=False, tickSize=0,
                                     labelPadding=7, titlePadding=10),
                     theme=None, width="stretch")


def map_view(frame, clusters=False, *, height=305):
    sample = frame.sample(min(len(frame), 4500), random_state=SEED).copy()
    if clusters:
        dist = sample[["longitude", "latitude"]].to_numpy()[:, None] - np.array(report["centers"])
        sample["Klaster"] = np.square(dist).sum(axis=2).argmin(axis=1) + 1
        color = alt.Color("Klaster:N", scale=alt.Scale(scheme="tableau10"))
    else:
        color = alt.Color(TARGET + ":Q", scale=alt.Scale(scheme="viridis", domain=[15000, 500001]),
                          legend=alt.Legend(title="US$", format="~s", orient="bottom"))
    sample["Lokasi"] = sample[CAT].map(ZONE)
    layer = alt.Chart(sample).mark_circle(size=65 if len(sample) < 100 else 23, opacity=.79).encode(
        x=alt.X("longitude:Q", title="Bujur", scale=alt.Scale(domain=[-125, -114])),
        y=alt.Y("latitude:Q", title="Lintang", scale=alt.Scale(domain=[32, 42.5])),
        color=color,
        tooltip=[alt.Tooltip(TARGET + ":Q", title="Nilai median", format="$,.0f"),
                 "Lokasi", alt.Tooltip("longitude:Q", title="Bujur"),
                 alt.Tooltip("latitude:Q", title="Lintang")])
    chart(layer.interactive(), height)
    st.caption(f"Peta menampilkan {number(len(sample))} dari {number(len(frame))} wilayah. "
               "Geser atau perbesar untuk melihat detail.")


def compare_locations(selected):
    medians = df.groupby(CAT)[TARGET].median().sort_values(ascending=False)
    bars = []
    for zone, value in medians.items():
        state = "chosen" if selected in ("Semua", zone) else ""
        bars.append(f"""<div class="{state}">
            <div class="line-label"><span>{ZONE[zone]}</span><strong>{money(value)}</strong></div>
            <div class="track"><div style="width:{value / medians.max():.3%}"></div></div></div>""")
    st.html('<div class="compare">' + "".join(bars) + '</div>')


def home():
    coast = b64encode((ROOT / "coast.svg").read_bytes()).decode("ascii")
    st.html(f"""<section class="hero"><div class="hero-copy">
        <div class="hero-label">Machine Learning · Sensus 1990</div>
        <h1>California Housing</h1>
        <p>Jelajahi nilai rumah per wilayah sensus, bandingkan enam model regresi, dan coba prediksi sendiri.</p>
        </div><div class="panorama" aria-hidden="true"
        style="background-image:url(data:image/svg+xml;base64,{coast})"></div></section>{team()}""")
    with st.container(key="route"):
        steps = [("eda", "Jelajahi data", "explore"), ("prep", "Siapkan data", "tune"),
                 ("metrics", "Evaluasi model", "bar_chart"), ("predict", "Coba prediksi", "arrow_forward")]
        for col, (key, label, icon) in zip(st.columns(4), steps):
            col.page_link(pages[key], label=label, icon=f":material/{icon}:", width="stretch")

    stats([(":material/map: Wilayah sensus", number(len(df))),
           (":material/house: Nilai median", money(df[TARGET].median())),
           (":material/target: RMSE terendah", money(best.RMSE)),
           (":material/monitoring: R² validasi acak", number(best.R2, 5))])

    with st.container(key="location_view"):
        left, right = st.columns([1.22, 1])
    with right, st.container(key="places"):
        st.subheader("Bandingkan lokasi", anchor=False)
        zone = st.selectbox("Lokasi pada peta", ["Semua", *ZONE], key="home_zone",
                            format_func=lambda z: ZONE.get(z, "Semua lokasi"))
        compare_locations(zone)
        chosen = df if zone == "Semua" else df[df[CAT] == zone]
        if zone == "ISLAND":
            st.caption("Hanya lima wilayah pulau. Median ini perlu ditafsirkan dengan hati-hati.")
        elif zone == "Semua":
            st.caption("Setiap batang menunjukkan median nilai rumah dalam satu kategori lokasi (USD tahun 1990).")
        else:
            change = chosen[TARGET].median() - df[TARGET].median()
            direction = "di atas" if change > 0 else "di bawah"
            st.caption(f"Median {ZONE[zone].lower()} berada {money(abs(change))} {direction} median seluruh data.")
    with left, st.container(key="map"):
        st.subheader("Peta nilai rumah", anchor=False)
        map_view(chosen, height=272)
    with st.expander("Apa arti skor model di beranda?", icon=":material/insights:"):
        st.write(f"Pada validasi acak lima lipatan, **HistGradientBoosting** memiliki RMSE terendah "
                 f"({number(best.RMSE, 2)} USD). RMSE memberi bobot lebih besar pada kesalahan besar.")
        st.write(f"R² turun dari {number(best.R2, 5)} menjadi {number(spatial.R2, 5)} saat wilayah uji "
                 "dipisahkan secara geografis. Hasil di wilayah baru perlu diuji kembali.")
        st.page_link(pages["metrics"], label="Lihat perbandingan enam model", icon=":material/bar_chart:")
    st.caption("Sumber data · Sensus California 1990. Angka menunjukkan nilai historis per wilayah sensus.")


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
           ("Data kamar tidur kosong", number(part.total_bedrooms.isna().sum())),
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
        if field == TARGET:
            capped = int((part[TARGET] == 500001).sum())
            st.write(f"Nilai {number(500001)} USD tercatat di {number(capped)} wilayah pada pilihan ini. "
                     "Batas pencatatan ini menyulitkan perbandingan antarwilayah mahal.")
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
    tips = {"RMSE": "Kesalahan besar mendapat bobot lebih tinggi. Nilai yang lebih kecil lebih baik.",
            "MAE": "Rata-rata selisih absolut antara nilai prediksi dan nilai sensus. Semakin kecil, semakin baik.",
            "R2": "Skor ini membandingkan model dengan prediksi rata-rata. Semakin dekat ke 1, semakin baik."}
    st.caption(tips[metric])
    st.subheader(f"{order.index[0]} unggul pada {('R²' if metric == 'R2' else metric)}")
    tab = order.rename_axis("Model").reset_index()
    chart(alt.Chart(tab).mark_bar(cornerRadiusEnd=5, size=24).encode(
        x=alt.X(metric + ":Q", title="R²" if metric == "R2" else metric + " (US$)"),
        y=alt.Y("Model:N", sort=order.index.tolist(), title=None),
        color=alt.condition(alt.datum.Model == order.index[0], alt.value(TEAL), alt.value("#a9cfc9")),
        tooltip=["Model", "RMSE", "MAE", "R2"]), 225)
    table_scores(order[["MAE", "RMSE", "R2"]])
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


def scenario_comparison(result):
    initial, modified = result.iloc[0], result.iloc[1]
    difference = round(modified.prediksi_usd - initial.prediksi_usd, 2)
    direction = "Naik" if difference > 0 else "Turun" if difference < 0 else "Tetap"
    changes = [key for key in FEATURES if initial[key] != modified[key]]

    def display(key, value):
        if key == CAT:
            return ZONE[value]
        return number(value, 4 if key in ("longitude", "latitude", "median_income") else 0)

    st.subheader("Perbandingan skenario", anchor=False)
    if not changes:
        st.info("Semua nilai masih sama dengan contoh awal. Coba ubah pendapatan median, lalu klik Bandingkan skenario lagi.")
    summary = f"{direction} {number(abs(difference / initial.prediksi_usd) * 100, 2)}%" if initial.prediksi_usd else direction
    stats([("Estimasi awal", f"US$ {number(initial.prediksi_usd, 2)}"),
           ("Estimasi baru", f"US$ {number(modified.prediksi_usd, 2)}"),
           (f"Selisih · {summary}", f"US$ {number(abs(difference), 2)}")])
    if changes:
        with st.expander(f"Variabel yang diubah ({len(changes)})", expanded=True):
            st.table(pd.DataFrame({
                "Variabel": [LABEL[key] for key in changes],
                "Awal": [display(key, initial[key]) for key in changes],
                "Baru": [display(key, modified[key]) for key in changes],
            }).set_index("Variabel"))
    st.caption("Kedua perkiraan memakai model yang sama dan dolar AS tahun 1990. "
               "Simulasi ini tidak membuktikan hubungan sebab akibat.")
    export = result.copy()
    export.insert(0, "skenario", ["Awal", "Baru"])
    st.download_button("Unduh perbandingan CSV", export.to_csv(index=False),
                       "perbandingan.csv", "text/csv", on_click="ignore")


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
            if key == "median_income":
                params["help"] = "Gunakan skala pendapatan pada data sensus, seperti angka pada contoh awal."
            record[key] = cols[i % 3].number_input(LABEL[key], dtype(df[key].min()),
                            dtype(df[key].max()), dtype(example[key]), **params)
        record[CAT] = cols[2].selectbox("Lokasi terhadap laut", list(ZONE),
                          index=list(ZONE).index(example[CAT]), format_func=ZONE.get)
        st.caption("Ubah satu atau beberapa nilai, misalnya pendapatan median. Klik **Bandingkan skenario** "
                   "untuk melihat perkiraan nilai rumah sebelum dan sesudah perubahan, beserta selisihnya.")
        with st.container(horizontal=True):
            submit = st.form_submit_button("Hitung estimasi", type="primary")
            compare = st.form_submit_button("Bandingkan skenario", icon=":material/compare_arrows:")
    if submit or compare:
        rows = [example[FEATURES].to_dict(), record] if compare else [record]
        try:
            result = predict(pd.DataFrame(rows), df, report)
        except (ValueError, OSError) as err:
            st.error(str(err))
            return
        if compare:
            scenario_comparison(result)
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
    heading("06  /  Dokumentasi", "Tentang proyek", "Praktikum Machine Learning · Tahun akademik 2026/2027")
    st.html(team())
    st.write("**Teknik Informatika** · Fakultas Ilmu Komputer · Universitas Pamulang")
    st.caption(f"Dosen pengampu · {LECTURER}")
    st.write("Target adalah median nilai rumah pada wilayah sensus California tahun 1990. Model ini dibuat untuk pembelajaran dan tidak menaksir harga pasar saat ini.")
    st.subheader("Kesimpulan & saran")
    st.write("**HistGradientBoosting** menghasilkan RMSE terendah, sementara **Random Forest** memiliki "
             "rata-rata selisih absolut terkecil. Aplikasi menggunakan HistGradientBoosting karena kesalahan "
             "besar lebih diperhitungkan dalam RMSE.")
    st.write("Pada uji wilayah baru, R² turun di bawah 0,80 dan MAE melebihi 35.000 USD. "
             "Untuk memperkirakan nilai rumah saat ini, gunakan data terbaru dan uji kembali pada wilayah tujuan.")
    st.subheader("Penerapan Bab 3–7")
    st.table(pd.DataFrame({"Bab": ["3 · SVM", "4 · Decision Tree", "5 · Random Forest", "6 · K-Means", "7 · Naïve Bayes"],
        "Implementasi": ["SVR dengan standardisasi target per lipatan", "Regresi pohon sebagai pembanding 80/20",
        "Optimasi dan uji PCA", "Enam klaster lokasi dan skor silhouette", "Klasifikasi tambahan di atas median latih"]}).set_index("Bab"))
    st.write("Buku acuan — Abu Tholib, Implementasi Machine Learning Berbasis Web dengan Framework Streamlit. Alur aplikasi mengikuti persiapan data, pemodelan, evaluasi, penyimpanan model, dan prediksi.")
    st.markdown("[Dataset California Housing dari repositori pendamping Aurélien Géron](https://github.com/ageron/handson-ml2/tree/master/datasets/housing) · [Kode aplikasi](https://github.com/ilhammuarif/california-housing-k14)")
    st.caption("Referensi antarmuka · [Telco Churn](https://telco-churn-web.streamlit.app/) "
               "dan [WDBC](https://wdbc-classification.streamlit.app/).")


pages = {
    "home": st.Page(home, title="Beranda", icon=":material/home:", default=True),
    "eda": st.Page(exploration, title="Eksplorasi data (EDA)", icon=":material/explore:", url_path="eda"),
    "prep": st.Page(processing, title="Persiapan data & PCA", icon=":material/tune:", url_path="persiapan"),
    "metrics": st.Page(evaluation, title="Evaluasi model", icon=":material/bar_chart:", url_path="evaluasi"),
    "predict": st.Page(single, title="Satu wilayah", icon=":material/house:", url_path="prediksi"),
    "batch": st.Page(batch, title="Banyak wilayah (CSV)", icon=":material/table_view:", url_path="csv"),
    "about": st.Page(about, title="Tentang proyek", icon=":material/info:", url_path="tentang"),
}
current = st.navigation(list(pages.values()), position="hidden")
with st.sidebar:
    st.html(BRAND)
    for group, keys in [("Proyek", ("home", "eda")), ("Pemodelan", ("prep", "metrics")),
                        ("Prediksi", ("predict", "batch")), ("Informasi", ("about",))]:
        st.html(f'<div class="nav-title">{group}</div>')
        for key in keys:
            with st.container(key="active_link" if current is pages[key] else f"link_{key}"):
                st.page_link(pages[key], width="stretch")
    st.html(team(sidebar=True))
current.run()
