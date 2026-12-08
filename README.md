# Telekom Müşteri Kaybı (Churn) Tahmini

## Amaç
Bir telekom müşterisinin hizmetten ayrılıp ayrılmayacağını tahmin etmek. Böylece riskli müşterilere önceden ulaşılabilir. Problem türü **ikili sınıflandırma**, hedef değişken `Churn`.

## Veri seti
[IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) örnek veri seti (`telco_churn.csv`): 7043 müşteri, 21 sütun (demografi, alınan hizmetler, sözleşme ve ödeme bilgileri). Müşterilerin yaklaşık %26,5'i ayrılmış.

## Nasıl çalıştırılır
```bash
pip install -r requirements.txt
python churn_final.py
```

## Yapılan adımlar
- **Eksik değer:** `TotalCharges` sütununda 11 eksik var, medyan ile dolduruldu.
- **Aykırı değer:** IQR yöntemi. Yalnızca `odeme_degisimi` sütununda aykırı değer çıktı (train setinde 324); satır silinmedi, sınıra kırpıldı.
- **Encoding ve ölçekleme:** One-Hot Encoding ve StandardScaler.
- **Yeni öznitelikler:** `ek_hizmet_sayisi`, `odeme_degisimi`, `yeni_musteri`, `otomatik_odeme`.
- **Öznitelik seçimi:** Lasso (L1) tabanlı; 44 değişkenden 19'u seçildi.
- **Bölme:** %60 train, %20 validation, %20 test (stratify).
- Doldurma, kırpma, ölçekleme ve seçim Pipeline içinde yapıldı (veri sızıntısını önlemek için).

## Model karşılaştırması
| Model | Validation F1 | Recall | Precision | ROC-AUC | 5-katlı CV F1 (train) |
|---|---|---|---|---|---|
| Random Forest | 0.644 | 0.791 | 0.543 | 0.856 | 0.621 ± 0.017 |
| Logistic Regression | 0.636 | 0.821 | 0.519 | 0.859 | 0.623 ± 0.022 |
| Decision Tree | 0.615 | 0.746 | 0.522 | 0.838 | 0.603 ± 0.011 |
| KNN | 0.600 | 0.580 | 0.622 | 0.844 | 0.580 ± 0.031 |

Sınıflar dengesiz olduğu için ana metrik F1 seçildi.

**Grid Search (Random Forest):** `max_depth=10`, `min_samples_leaf=3`. CV F1 0.625, validation F1 0.638. Ayarlama belirgin bir iyileşme sağlamadı.

## Test sonuçları
Son model train + validation verisiyle eğitildi.

Accuracy 0.746, Precision 0.514, Recall 0.781, F1 0.620, ROC-AUC 0.829

| | Tahmin: kalır | Tahmin: ayrılır |
|---|---|---|
| Gerçek: kalır | 759 | 276 |
| Gerçek: ayrılır | 82 | 292 |

## Yorum
- Validation F1'e göre **Random Forest** seçildi. Logistic Regression ile fark çok küçük; yorumlanabilirlik öncelikliyse o da iyi bir seçimdir.
- Model ayrılan 374 müşterinin 292'sini yakaladı. Buna karşılık "ayrılır" dediklerinin yaklaşık yarısı yanlış alarm.
- Accuracy (0.746), herkese "kalır" demekten (0.735) çok az yüksek. Bu yüzden tek başına accuracy yanıltıcı olur.

## Açıklanabilirlik
Permutation importance'a göre en önemli değişkenler `Contract`, `MonthlyCharges`, `tenure` ve `InternetService`. Ayrılma oranı aylık sözleşmede %43, bir yıllıkta %11, iki yıllıkta %3.

Ürettiğim `odeme_degisimi` özniteliğinin hedefle korelasyonu neredeyse sıfır, yani tek başına katkı sağlamadı.

## Sınırlılıklar
- Tek bir örnek veri seti; gerçek bir şirkete genellenemeyebilir.
- Zaman bilgisi yok, müşterinin **ne zaman** ayrılacağı tahmin edilemiyor.
- Karar eşiği (0.5) iş maliyetine göre ayarlanmadı.
- İlişkiler nedensellik göstermez.
