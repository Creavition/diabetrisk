
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score
)
from sklearn.ensemble import RandomForestClassifier


# Sayfa ayarları

st.set_page_config(page_title="Diyabet Risk Tahmini", layout="wide")
CSV_NAME = "diabetes_prediction_dataset.csv"



@st.cache_data
def load_data():
    if not os.path.exists(CSV_NAME):
        raise FileNotFoundError(f"'{CSV_NAME}' bulunamadı. app.py ile aynı klasörde olmalı.")
    df0 = pd.read_csv(CSV_NAME)

    rename_map = {
        "gender": "cinsiyet",
        "age": "yaş",
        "hypertension": "hipertansiyon",
        "heart_disease": "kalp_hastalığı",
        "smoking_history": "sigara",
        "bmi": "vücut_kitle_indeksi",
        "HbA1c_level": "HbA1c_düzeyi",
        "blood_glucose_level": "kan_şekeri_düzeyi",
        "diabetes": "diyabet"
    }
    df0 = df0.rename(columns={k: v for k, v in rename_map.items() if k in df0.columns})

    if "diyabet" not in df0.columns:
        raise ValueError("Hedef kolon 'diyabet' bulunamadı.")
    return df0

df = load_data()


# Yardımcılar

def center_area():
    _, mid, _ = st.columns([1, 2.2, 1])
    return mid

def numeric_stats(series: pd.Series):
    s = series.dropna()
    return float(s.min()), float(s.max()), float(s.median())


# Model eğitimi + stratify split (cache)

@st.cache_resource
def train_model_and_split(df: pd.DataFrame):
    target_col = "diyabet"
    X = df.drop(target_col, axis=1)
    y = df[target_col].astype(int)

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = [c for c in X.columns if c not in categorical_cols]

    # Stratify: sınıf oranlarını train/test'te korur
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        shuffle=True,
        stratify=y,
        random_state=42
    )

    numeric_transformer = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("sayısal", numeric_transformer, numeric_cols),
            ("kategorik", categorical_transformer, categorical_cols),
        ],
        remainder="drop"
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )

    model = Pipeline(steps=[("ön_işleme", preprocess), ("model", clf)])
    model.fit(X_train, y_train)

    # Test metrikleri
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, y_pred)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_proba),
        "cm": cm
    }

    # Split özet sayıları
    split_info = {
        "train_total": int(len(y_train)),
        "train_diabet_1": int((y_train == 1).sum()),
        "train_diabet_0": int((y_train == 0).sum()),
        "test_total": int(len(y_test)),
        "test_diabet_1": int((y_test == 1).sum()),
        "test_diabet_0": int((y_test == 0).sum()),
    }

    return model, metrics, split_info, numeric_cols, categorical_cols, X_train.columns.tolist()

model, metrics, split_info, numeric_cols, categorical_cols, feature_order = train_model_and_split(df)

# Aralıklar & kategori seçenekleri
ranges = {col: numeric_stats(df[col]) for col in numeric_cols}
cat_options = {col: sorted(df[col].dropna().astype(str).unique().tolist()) for col in categorical_cols}


# Başlık
st.markdown("<h2 style='text-align:center;margin-bottom:0;'>Diyabet Risk Tahmini</h2>", unsafe_allow_html=True)
st.write("")


# 1) CİNSİYET DAĞILIMI
mid = center_area()
with mid:
    st.markdown("###  Cinsiyet Dağılımı")
    gender_counts = df["cinsiyet"].value_counts(dropna=False).rename_axis("cinsiyet").reset_index(name="kişi_sayısı")
    st.dataframe(gender_counts, use_container_width=True)

    fig = plt.figure(figsize=(7, 3.6))
    plt.bar(gender_counts["cinsiyet"].astype(str), gender_counts["kişi_sayısı"])
    plt.xlabel(""); plt.ylabel("")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.markdown('<div style="margin-bottom: 200px;"></div>', unsafe_allow_html=True)


# 2) DİYABET DAĞILIMI

mid = center_area()
with mid:
    st.markdown("###  Diyabet Dağılımı ( 1 : Var/ 2 : Yok)")
    diab_counts = df["diyabet"].value_counts(dropna=False).rename_axis("diyabet").reset_index(name="kişi_sayısı")
    st.dataframe(diab_counts, use_container_width=True)

    fig = plt.figure(figsize=(7, 3.6))
    plt.bar(diab_counts["diyabet"].astype(str), diab_counts["kişi_sayısı"])
    plt.xlabel(""); plt.ylabel("")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.markdown('<div style="margin-bottom: 200px;"></div>', unsafe_allow_html=True)



# 3) TRAIN / TEST BİLGİSİ

mid = center_area()
with mid:
    st.markdown("### Veri Bölünmesi (Stratify)")
    train_df = pd.DataFrame({
        "set": ["Eğitim (Train)", "Test"],
        "toplam": [split_info["train_total"], split_info["test_total"]],
        "diyabet_var_1": [split_info["train_diabet_1"], split_info["test_diabet_1"]],
        "diyabet_yok_0": [split_info["train_diabet_0"], split_info["test_diabet_0"]],
    })
    st.dataframe(train_df, use_container_width=True)
    st.markdown('<div style="margin-bottom: 200px;"></div>', unsafe_allow_html=True)


# 4) CONFUSION MATRIX

mid = center_area()
with mid:
    st.markdown("###  Confusion Matrix (TN/FP/FN/TP)")
    cm = metrics["cm"]
    TN, FP, FN, TP = cm.ravel()

    st.write(f"True Negative (TN): **{TN}**")
    st.write(f"False Positive (FP): **{FP}**")
    st.write(f"False Negative (FN): **{FN}**")
    st.write(f"True Positive (TP): **{TP}**")

    cm_df = pd.DataFrame(
        cm,
        index=["Gerçek: Diyabet Yok (0)", "Gerçek: Diyabet Var (1)"],
        columns=["Tahmin: Diyabet Yok (0)", "Tahmin: Diyabet Var (1)"]
    )
    st.dataframe(cm_df, use_container_width=True)

    fig = plt.figure(figsize=(6.2, 5.2))
    plt.imshow(cm)
    plt.xticks([0, 1], ["Tahmin 0", "Tahmin 1"])
    plt.yticks([0, 1], ["Gerçek 0", "Gerçek 1"])
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center")
    plt.colorbar()
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.markdown('<div style="margin-bottom: 200px;"></div>', unsafe_allow_html=True)


# 5) DEĞİŞKEN ÖNEMLİLİĞİ

mid = center_area()
with mid:
    st.markdown("### Özniteliklerin Diyabete Etkisi")

    feature_names = model.named_steps["ön_işleme"].get_feature_names_out()
    importances = model.named_steps["model"].feature_importances_
    fi_raw = pd.DataFrame({"tekil_özellik": feature_names, "önem": importances})

    def original_col(name: str) -> str:
        if name.startswith("sayısal__"):
            return name.replace("sayısal__", "")
        if name.startswith("kategorik__"):
            tmp = name.replace("kategorik__", "")
            return tmp.split("_")[0]  # sigara_never -> sigara
        return name

    fi_raw["Özellik"] = fi_raw["tekil_özellik"].apply(original_col)
    fi_grouped = (
        fi_raw.groupby("Özellik", as_index=False)["önem"]
        .sum()
        .sort_values("önem", ascending=False)
        .rename(columns={"önem": "Önem (Toplam)"})
    )

    st.dataframe(fi_grouped, use_container_width=True)

    fig = plt.figure(figsize=(8.2, 3.8))
    plt.bar(fi_grouped["Özellik"].astype(str), fi_grouped["Önem (Toplam)"])
    plt.xticks(rotation=45, ha="right")
    plt.xlabel(""); plt.ylabel("")
    plt.tight_layout()
    st.pyplot(fig, clear_figure=True)
    st.markdown('<div style="margin-bottom: 200px;"></div>', unsafe_allow_html=True)


# 6) MODEL SONUÇLARI

mid = center_area()
with mid:
    st.markdown("### Model Sonuçları")
    st.write(f"Doğruluk (Accuracy): **%{metrics['accuracy']*100:.2f}**")
    st.write(f"Precision: **{metrics['precision']:.4f}**")
    st.write(f"Recall: **{metrics['recall']:.4f}**")
    st.write(f"F1-Score: **{metrics['f1']:.4f}**")
    st.write(f"ROC-AUC: **{metrics['roc_auc']:.4f}**")


st.write("")
st.markdown("---")

# Etiket 
GENDER_TR = {"Female": "Kadın", "Male": "Erkek", "Other": "Diğer"}
SMOKE_TR = {
    "No Info": "Bilgi yok",
    "current": "Şu an içiyor",
    "ever": "Bir dönem içmiş",
    "former": "Eski içici",
    "never": "Hiç içmemiş",
    "not current": "Şu an içmiyor"
}

def make_label_map(options, tr_map):
    labels = []
    label_to_raw = {}
    for raw in options:
        tr = tr_map.get(raw, raw)
        label = f"{raw} ({tr})"
        labels.append(label)
        label_to_raw[label] = raw
    return labels, label_to_raw




# 7) TAHMİN FORMU 

mid = center_area()
with mid:
    st.markdown("### Diyabet Risk Tahmini ")

    required_cols = [
        "cinsiyet", "sigara", "yaş", "hipertansiyon", "kalp_hastalığı",
        "vücut_kitle_indeksi", "HbA1c_düzeyi", "kan_şekeri_düzeyi"
    ]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        st.error(f"CSV içinde beklenen sütun(lar) eksik: {missing}")
        st.stop()

    gender_raw_opts = cat_options.get("cinsiyet", ["Female", "Male"])
    smoke_raw_opts = cat_options.get("sigara", ["No Info"])

    gender_labels, gender_label_to_raw = make_label_map(gender_raw_opts, GENDER_TR)
    smoke_labels, smoke_label_to_raw = make_label_map(smoke_raw_opts, SMOKE_TR)

    yaş_min, yaş_max, yaş_med = ranges["yaş"]
    bmi_min, bmi_max, bmi_med = ranges["vücut_kitle_indeksi"]
    hba1c_min, hba1c_max, hba1c_med = ranges["HbA1c_düzeyi"]
    glc_min, glc_max, glc_med = ranges["kan_şekeri_düzeyi"]

    with st.form("predict_form"):
        # --- Satır 1
        r1c1, r1c2 = st.columns(2)
        with r1c1:
            gender_default_label = next((x for x in gender_labels if x.startswith("Female ")), gender_labels[0])
            cinsiyet_label = st.selectbox(
                "Cinsiyet",
                options=gender_labels,
                index=gender_labels.index(gender_default_label)
            )
        with r1c2:
            smoke_default_label = smoke_labels[0]
            sigara_label = st.selectbox(
                "Sigara Geçmişi",
                options=smoke_labels,
                index=smoke_labels.index(smoke_default_label)
            )

        # --- Satır 2
        r2c1, r2c2 = st.columns(2)
        with r2c1:
            yaş = st.number_input(
                f"Yaş ({int(yaş_min)}–{int(yaş_max)})",
                min_value=int(yaş_min),
                max_value=int(yaş_max),
                value=int(round(yaş_med)),
                step=1
            )
        with r2c2:
            hipertansiyon = st.number_input(
                "Hipertansiyon (0–1)",
                min_value=0,
                max_value=1,
                value=0,
                step=1
            )

        # --- Satır 3
        r3c1, r3c2 = st.columns(2)
        with r3c1:
            kalp_hastalığı = st.number_input(
                "Kalp Hastalığı (0–1)",
                min_value=0,
                max_value=1,
                value=0,
                step=1
            )
        with r3c2:
            vki = st.number_input(
                f"Vücut Kitle İndeksi ({bmi_min:.2f}–{bmi_max:.2f})",
                min_value=float(bmi_min),
                max_value=float(bmi_max),
                value=float(round(bmi_med, 2))
            )

        # --- Satır 4
        r4c1, r4c2 = st.columns(2)
        with r4c1:
            hba1c = st.number_input(
                f"HbA1c Düzeyi ({hba1c_min:.2f}–{hba1c_max:.2f})",
                min_value=float(hba1c_min),
                max_value=float(hba1c_max),
                value=float(round(hba1c_med, 2))
            )
        with r4c2:
            glc = st.number_input(
                f"Kan Şekeri Düzeyi ({glc_min:.2f}–{glc_max:.2f})",
                min_value=float(glc_min),
                max_value=float(glc_max),
                value=float(round(glc_med, 2))
            )

        submit = st.form_submit_button("Riski Hesapla")

    st.markdown(
        "**Açıklamalar:**\n\n"
        "- **Hipertansiyon:** `0` = Yok, `1` = Var\n"
        "- **Kalp Hastalığı:** `0` = Yok, `1` = Var\n"
        "- **Not:** Tek bir değer sonucu tek başına belirlemez. HbA1c ve kan şekeri gibi değişkenler genelde daha belirleyicidir."
    )

    if submit:
        cinsiyet = gender_label_to_raw[cinsiyet_label]
        sigara = smoke_label_to_raw[sigara_label]

        input_data = {
            "cinsiyet": cinsiyet,
            "yaş": int(yaş),
            "hipertansiyon": int(hipertansiyon),
            "kalp_hastalığı": int(kalp_hastalığı),
            "sigara": sigara,
            "vücut_kitle_indeksi": float(vki),
            "HbA1c_düzeyi": float(hba1c),
            "kan_şekeri_düzeyi": float(glc)
        }

        X_input = pd.DataFrame([input_data], columns=feature_order)
        risk_pct = float(model.predict_proba(X_input)[0][1] * 100)

        st.markdown("####  Tahmin Sonucu")
        st.metric("Diyabet Riski (%)", f"{risk_pct:.2f}")

        if risk_pct >= 70:
            st.error("Yüksek risk")
        elif risk_pct >= 40:
            st.warning("Orta risk")
        else:
            st.success("Düşük risk")
