"""Input yang diizinkan hanya tabel fitur wilayah, tanpa berkas model eksternal."""
from io import BytesIO
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits
from train import ROOT, CAT, LEVELS, TARGET, digest

LABEL = {
    "longitude": "Bujur", "latitude": "Lintang", "housing_median_age": "Usia median rumah",
    "total_rooms": "Jumlah ruangan", "total_bedrooms": "Kamar tidur", "population": "Penduduk",
    "households": "Rumah tangga", "median_income": "Pendapatan median",
    CAT: "Lokasi terhadap laut", TARGET: "Median nilai rumah",
}
FEATURES = [k for k in LABEL if k != TARGET]
ZONE = {"<1H OCEAN": "Kurang dari 1 jam ke laut", "INLAND": "Pedalaman",
        "ISLAND": "Pulau", "NEAR BAY": "Dekat teluk", "NEAR OCEAN": "Dekat laut"}


def number(value, digits=0):
    return f"{value:,.{digits}f}".translate(str.maketrans(",.", ".,"))


def money(value):
    return f"US$ {number(value)}"


@st.cache_data
def dataset():
    report = json.loads((ROOT / "evaluation.json").read_text(encoding="utf-8"))
    if digest(ROOT / "housing.csv") != report["dataset"]:
        raise ValueError("Versi dataset berbeda dari versi pelatihan.")
    return pd.read_csv(ROOT / "housing.csv"), report, pd.read_csv(ROOT / "folds.csv")


@st.cache_resource
def trained(expected):
    path = ROOT / "model.joblib"
    if digest(path) != expected:
        raise ValueError("Berkas model tidak sesuai hasil pelatihan.")
    return joblib.load(path)


def validate(frame, reference):
    if sorted(frame.columns) != sorted(FEATURES):
        raise ValueError("Gunakan sembilan kolom persis seperti templat, tanpa kolom target atau ID.")
    if not 1 <= len(frame) <= 5000:
        raise ValueError("Tabel harus berisi 1 sampai 5.000 baris.")
    result = frame.loc[:, FEATURES].copy()
    result[CAT] = result[CAT].astype(str).str.strip().str.upper()
    if not result[CAT].isin(LEVELS).all():
        raise ValueError("Kategori ocean_proximity tidak dikenali. Ikuti contoh di templat.")
    for key in FEATURES[:-1]:
        try:
            field = pd.to_numeric(result[key], errors="raise")
        except (ValueError, TypeError):
            raise ValueError(f"{LABEL[key]} harus berupa angka dengan titik desimal.") from None
        present = field.dropna() if key == "total_bedrooms" else field
        low, high = reference[key].min(), reference[key].max()
        if not np.isfinite(present).all() or not present.between(low, high).all():
            raise ValueError(f"{LABEL[key]} harus berada dalam rentang {low} sampai {high}.")
        if key not in ["latitude", "longitude", "median_income"] and (present % 1 != 0).any():
            raise ValueError(f"{LABEL[key]} harus berupa bilangan bulat.")
        result[key] = field
    if (result.total_bedrooms > result.total_rooms).any():
        raise ValueError("Kamar tidur tidak boleh melebihi jumlah ruangan.")
    return result


def parse_csv(raw, reference):
    if len(raw) > 2_000_000:
        raise ValueError("Ukuran maksimum 2 MB.")
    try:
        frame = pd.read_csv(BytesIO(raw), encoding="utf-8-sig", nrows=5001,
                            keep_default_na=False, na_values=[""], compression=None)
    except (ValueError, UnicodeError, pd.errors.ParserError) as exc:
        raise ValueError("Gunakan CSV UTF-8 yang dipisahkan koma.") from exc
    if not isinstance(frame.index, pd.RangeIndex):
        raise ValueError("Ada baris yang melebihi jumlah kolom templat.")
    return validate(frame, reference)


def predict(frame, reference, report):
    checked = validate(frame, reference)
    with threadpool_limits(limits=2):
        values = trained(report["model"]).predict(checked)
    checked["prediksi_usd"] = values.round(2)
    return checked
