"""
Uçtan Uca Makine Öğrenmesi Projesi: Telekom Müşteri Kaybı (Churn) Tahmini

Amaç:
    Bir telekom müşterisinin hizmetten ayrılıp ayrılmayacağını tahmin etmek.
    Problem türü: İKİLİ SINIFLANDIRMA. Hedef değişken: Churn (1 = ayrılır).

Kullanılan kütüphaneler:
    numpy, pandas, scikit-learn

Çalıştırma:
    1) pip install -r requirements.txt
    2) python churn_final.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

RASTGELE = 42
VERI_DOSYASI = Path(__file__).parent / "telco_churn.csv"


class AykiriDegerSinirlayici(BaseEstimator, TransformerMixin):
    """Değerleri IQR sınırlarına kırpar. Sınırlar yalnızca eğitim verisinden öğrenilir."""

    def fit(self, X, y=None):
        q1, q3 = np.percentile(X, [25, 75], axis=0)
        self.alt_ = q1 - 1.5 * (q3 - q1)
        self.ust_ = q3 + 1.5 * (q3 - q1)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(X, self.alt_, self.ust_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def baslik(metin):
    print(f"\n{'=' * 70}\n{metin}\n{'=' * 70}")


def oznitelik_uret(df):
    """Satır bazlı yeni öznitelikler (başka satırlardan bilgi kullanmaz)."""
    df = df.copy()
    hizmetler = ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                 "TechSupport", "StreamingTV", "StreamingMovies"]
    # Müşterinin aldığı ek hizmet sayısı
    df["ek_hizmet_sayisi"] = (df[hizmetler] == "Yes").sum(axis=1)
    # Güncel aylık ücret ile geçmiş ortalama ödeme arasındaki fark
    # (pozitifse ücret artmış demektir; tenure = 0 ise tanımsız, sonra doldurulur)
    ortalama = df["TotalCharges"] / df["tenure"].replace(0, np.nan)
    df["odeme_degisimi"] = df["MonthlyCharges"] - ortalama
    # İlk yılındaki müşteri mi?
    df["yeni_musteri"] = (df["tenure"] <= 12).astype(int)
    # Otomatik ödeme kullanıyor mu?
    df["otomatik_odeme"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    return df


def metrikler(model, X, y):
    tahmin = model.predict(X)
    return {
        "accuracy": accuracy_score(y, tahmin),
        "precision": precision_score(y, tahmin, zero_division=0),
        "recall": recall_score(y, tahmin),
        "f1": f1_score(y, tahmin),
        "roc_auc": roc_auc_score(y, model.predict_proba(X)[:, 1]),
    }


def main():
    # ---------- Veri okuma ----------
    df = pd.read_csv(VERI_DOSYASI)

    baslik("VERİ İNCELEME")
    print(df.head().T.to_string())
    print(f"\nSatır, sütun sayısı: {df.shape}")
    print("\nVeri tipleri:")
    print(df.dtypes.to_string())

    # TotalCharges metin olarak okunuyor; boş metinler NaN'a dönüşür
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    print("\nTemel istatistikler (sayısal):")
    print(df.describe().round(2).to_string())
    print("\nTemel istatistikler (kategorik):")
    print(df.select_dtypes(exclude="number").describe().T.to_string())
    print("\nHedef dağılımı (oran):")
    print(df["Churn"].value_counts(normalize=True).round(3).to_string())

    # ---------- Eksik değerler ----------
    baslik("EKSİK DEĞER KONTROLÜ")
    eksik = df.isnull().sum()
    print(eksik[eksik > 0].to_string())
    print("Eksikler Pipeline içinde (sayısal: medyan, kategorik: en sık değer) doldurulur.")

    # ---------- Öznitelik mühendisliği ----------
    y = (df["Churn"] == "Yes").astype(int)
    X = oznitelik_uret(df.drop(columns=["customerID", "Churn"]))

    # ---------- Train %60 / Validation %20 / Test %20 ----------
    X_train, X_gecici, y_train, y_gecici = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=RASTGELE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_gecici, y_gecici, test_size=0.5, stratify=y_gecici, random_state=RASTGELE)
    baslik("VERİ BÖLME")
    print(f"Train: {X_train.shape}, Validation: {X_val.shape}, Test: {X_test.shape}")

    sayisal = ["tenure", "MonthlyCharges", "TotalCharges", "ek_hizmet_sayisi",
               "odeme_degisimi"]
    ikili = ["SeniorCitizen", "yeni_musteri", "otomatik_odeme"]
    kategorik = [s for s in X.columns if s not in sayisal + ikili]

    # ---------- Aykırı değer ve korelasyon incelemesi (yalnızca train) ----------
    baslik("AYKIRI DEĞER İNCELEMESİ (IQR yöntemi, train)")
    for s in sayisal:
        q1, q3 = X_train[s].quantile([0.25, 0.75])
        alt, ust = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        adet = ((X_train[s] < alt) | (X_train[s] > ust)).sum()
        print(f"{s:18s} sınır: [{alt:9.1f}, {ust:9.1f}]  aykırı: {adet}")
    print("Satır silinmez; sınır dışı değer olursa Pipeline içinde sınıra kırpılır.")

    baslik("KORELASYON (sayısal değişkenler, train)")
    print(X_train[sayisal].assign(Churn=y_train).corr().round(2).to_string())

    # ---------- Ön işleme ve öznitelik seçimi ----------
    on_isleme = ColumnTransformer([
        ("sayisal", Pipeline([
            ("doldur", SimpleImputer(strategy="median")),
            ("aykiri", AykiriDegerSinirlayici()),
            ("olcekle", StandardScaler()),
        ]), sayisal),
        ("ikili", SimpleImputer(strategy="most_frequent"), ikili),
        ("kategorik", Pipeline([
            ("doldur", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore")),
        ]), kategorik),
    ], verbose_feature_names_out=False)

    # Lasso (L1) tabanlı seçim: katsayısı sıfırlanan değişkenler elenir
    secici = SelectFromModel(
        LogisticRegression(l1_ratio=1, solver="liblinear", C=0.1,
                           random_state=RASTGELE),
        threshold=1e-5)

    def akis_kur(model):
        return Pipeline([("on_isleme", clone(on_isleme)),
                         ("secim", clone(secici)),
                         ("model", model)])

    # ---------- Modeller ----------
    # Sınıflar dengesiz olduğu için class_weight="balanced" (KNN desteklemiyor)
    modeller = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "KNN": KNeighborsClassifier(n_neighbors=21),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, class_weight="balanced",
                                                random_state=RASTGELE),
        "Random Forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                                class_weight="balanced",
                                                random_state=RASTGELE),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RASTGELE)

    egitilmis, sonuclar = {}, []
    for ad, model in modeller.items():
        akis = akis_kur(model)
        cv_f1 = cross_val_score(akis, X_train, y_train, cv=cv, scoring="f1")
        egitilmis[ad] = akis.fit(X_train, y_train)
        sonuclar.append({"model": ad, **metrikler(akis, X_val, y_val),
                         "cv_f1_ort": cv_f1.mean(), "cv_f1_std": cv_f1.std()})

    baslik("ÖZNİTELİK SEÇİMİ SONUCU (L1)")
    ornek = egitilmis["Logistic Regression"]
    adlar = ornek["on_isleme"].get_feature_names_out()
    maske = ornek["secim"].get_support()
    print(f"{len(adlar)} değişkenden {maske.sum()} tanesi seçildi.")
    print("Elenenler:", ", ".join(adlar[~maske]) or "yok")

    tablo = pd.DataFrame(sonuclar).sort_values("f1", ascending=False)
    baslik("VALIDATION VE 5-KATLI ÇAPRAZ DOĞRULAMA SONUÇLARI")
    print(tablo.to_string(index=False, float_format="%.3f"))
    en_iyi = tablo.iloc[0]["model"]
    print(f"\nValidation F1'e göre seçilen model: {en_iyi}")

    # ---------- Hiperparametre ayarlama ----------
    izgaralar = {
        "Logistic Regression": {"model__C": [0.01, 0.1, 1, 10]},
        "KNN": {"model__n_neighbors": [11, 21, 31, 51],
                "model__weights": ["uniform", "distance"]},
        "Decision Tree": {"model__max_depth": [3, 5, 7, 10],
                          "model__min_samples_leaf": [1, 10, 30]},
        "Random Forest": {"model__max_depth": [6, 10, None],
                          "model__min_samples_leaf": [3, 5, 15]},
    }
    arama = GridSearchCV(akis_kur(modeller[en_iyi]), izgaralar[en_iyi],
                         cv=cv, scoring="f1")
    arama.fit(X_train, y_train)

    baslik(f"GRID SEARCH - {en_iyi}")
    print(f"En iyi parametreler: {arama.best_params_}")
    print(f"En iyi CV F1: {arama.best_score_:.3f}")
    print(f"Validation F1 (ayar sonrası): "
          f"{f1_score(y_val, arama.predict(X_val)):.3f}")

    # ---------- Test ----------
    # Son model train + validation ile yeniden eğitilir; test yalnızca burada kullanılır
    son_model = clone(arama.best_estimator_).fit(
        pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
    test = metrikler(son_model, X_test, y_test)
    cm = confusion_matrix(y_test, son_model.predict(X_test))

    baslik("TEST SONUÇLARI")
    print("Confusion Matrix (satır: gerçek, sütun: tahmin)")
    print(pd.DataFrame(cm, index=["Gerçek 0", "Gerçek 1"],
                       columns=["Tahmin 0", "Tahmin 1"]).to_string())
    print()
    for ad, deger in test.items():
        print(f"{ad:10s}: {deger:.3f}")
    print(f"Karşılaştırma: herkese 'kalır' diyen modelin accuracy'si "
          f"{1 - y_test.mean():.3f}")

    # ---------- Açıklanabilirlik ----------
    baslik("AÇIKLANABİLİRLİK: Permutation Importance (test, F1 düşüşü)")
    onem = permutation_importance(son_model, X_test, y_test, scoring="f1",
                                  n_repeats=20, random_state=RASTGELE)
    onemler = pd.Series(onem.importances_mean, index=X_test.columns)
    onemler = onemler.sort_values(ascending=False).head(8)
    print(onemler.round(4).to_string())


    # Önem skoru yön göstermediği için sözleşme tipine göre ayrılma oranına da bakılır
    print("\nSözleşme tipine göre ayrılma oranı (train):")
    print(y_train.groupby(X_train["Contract"]).mean().round(3).to_string())

    # ---------- Yorum ----------
    baslik("YORUM")
    print(f"En iyi model: {en_iyi} (test F1: {test['f1']:.3f}, "
          f"ROC-AUC: {test['roc_auc']:.3f})")
    print(f"Ayrılan {cm[1].sum()} müşterinin {cm[1, 1]} tanesi yakalandı; "
          f"{cm[0, 1]} müşteri için yanlış alarm verildi.")
    print("Önemli görünen değişkenler:", ", ".join(onemler.index[:4]))
    print("Sınırlılıklar: tek ve örnek bir veri seti, zaman bilgisi yok, "
          "0.5 karar eşiği maliyete göre ayarlanmadı, ilişkiler nedensellik göstermez.")


if __name__ == "__main__":
    main()
