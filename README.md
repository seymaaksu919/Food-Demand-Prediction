# Food Demand Prediction – Proje Yol Haritası

Bu projeyi baştan sona bir Data Science / Machine Learning portföy projesi olarak hazırlayacağız. Regresyon ve sınıflandırma olmak üzere iki problem çözeceğiz; her ikisinde de aynı üç algoritma ailesini kullanacağız:

- Random Forest
- XGBoost
- LightGBM

Veri setimiz, yemek dağıtım şirketinin gelecek haftalardaki sipariş talebini tahmin etmeyi amaçlayan **Food Demand Forecasting** veri seti. Yaklaşık 456 bin kayıt, 145 haftalık geçmiş veri ve yemek/dağıtım merkezi bilgileri içeriyor.

Veri setinin Kaggle sayfası ve veri sözlüğünü açıklayan GitHub kaynağı.

## Projenin hedefleri

**1. Regresyon problemi**

(Ana hedef)

`num_orders` sütununu tahmin edeceğiz. Yani belirli bir yemek ve dağıtım merkezinin sipariş sayısını tahmin edeceğiz.

---

**2. Sınıflandırma problemi**

(İkinci hedef)

Sipariş miktarını Low, Medium ve High şeklinde üç talep seviyesine ayırıp yeni kayıtların hangi seviyede olacağını tahmin edeceğiz.

Bu iki hedefi ayrı modellerle ele alacağız. Sınıflandırma seviyelerinin eşiklerini yalnızca eğitim verisinden belirleyeceğiz; test verisinden bilgi sızdırmayacağız.

## Projenin aşamaları

1. **Veri setini indirme ve projeyi hazırlama**
   - Kaggle'dan CSV dosyalarını indirme.
   - Python ortamını ve gerekli kütüphaneleri hazırlama.
   - `train.csv`, `test.csv`, `meal_info.csv`, `fulfilment_center_info.csv` dosyalarını inceleme.

   Kullanacağımız kütüphaneler: Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, XGBoost ve LightGBM.
2. **Data Understanding – Veriyi tanıma**
   - `shape`, `info()`, `describe()` incelemeleri.
   - Sütun isimleri ve veri tipleri.
   - Hedef değişkenin belirlenmesi.
   - Kategorik ve sayısal değişkenlerin ayrılması.
   - Üç veri dosyasının ortak sütunlar üzerinden birleştirilmesi.
3. **Exploratory Data Analysis (EDA)**
   - Eksik değer analizi.
   - Tekrarlanan kayıtların incelenmesi.
   - Sayısal değişkenlerin dağılımları.
   - Kategorik değişkenlerin frekansları.
   - Korelasyon analizi ve ısı haritası.
   - Haftalara göre sipariş değişimi.
   - Yemek kategorilerine ve merkezlere göre sipariş analizi.
   - Fiyat ve kampanyaların sipariş miktarıyla ilişkisi.
4. **Data Cleaning – Veri temizleme**
   - Eksik değerlerin incelenmesi ve uygun şekilde ele alınması.
   - Veri tiplerinin düzenlenmesi.
   - Yinelenen kayıtların kontrol edilmesi.
   - Hatalı veya tutarsız değerlerin incelenmesi.
   - Aykırı değerlerin tespiti.

   Yüksek sipariş değerlerini doğrudan silmeyeceğiz; bunlar gerçek talep davranışını temsil ediyor olabilir.
5. **Outlier Analysis – Aykırı değer analizi**
   - Boxplot ve IQR yöntemi.
   - Gerekirse Z-score incelemesi.
   - Aykırı değerlerin hedef değişken ve özellikler üzerindeki etkisi.
   - Aykırı değerleri tutma, dönüştürme veya çıkarma kararının gerekçelendirilmesi.
6. **Feature Engineering – Özellik mühendisliği**

   Yeni değişkenler oluşturacağız:
   - İndirim oranı: `(base_price - checkout_price) / base_price`
   - Fiyat farkı.
   - Kampanya ve ana sayfada öne çıkarılma bilgileri.
   - Hafta bilgisi.
   - Yemek ve dağıtım merkezi özelliklerinin birlikte değerlendirilmesi.
   - Geçmiş siparişlerden lag ve rolling özellikleri.

   Lag ve rolling özelliklerini yalnızca tahmin anında bilinebilecek geçmiş bilgilerle oluşturacağız.
7. **Data Transformation – Veri dönüşümleri**

   Deneyebileceğimiz yöntemler:
   - Log Transformation
   - Box-Cox Transformation
   - Yeo-Johnson Transformation

   Hedef değişkenin dağılımını da inceleyeceğiz. Özellikle regresyonda `num_orders` için `log1p` dönüşümünü deneyebiliriz. Sonuçları orijinal ölçeğe geri çevirerek değerlendireceğiz.
8. **Preprocessing – Veri ön işleme**
   - One-Hot Encoding.
   - Gerekli kategorik değişkenlerin kodlanması.
   - StandardScaler, MinMaxScaler ve RobustScaler yöntemlerinin etkisinin incelenmesi.
   - Gerekli modeller için Pipeline ve ColumnTransformer kullanımı.

   Ağaç tabanlı modellerde ölçeklendirme genellikle gerekli değildir; ancak kategorik değişkenlerin uygun şekilde işlenmesi gerekir.
9. **Train-Test Split – Veriyi ayırma**

   Veri haftalara dayalı olduğu için rastgele ayırma yapmayacağız.
   - Geçmiş haftalar eğitim verisi.
   - Daha sonraki haftalar test verisi.

   Aynı haftaya ait kayıtların eğitim ve test tarafına dağılmamasına dikkat edeceğiz.
10. **Regression – Regresyon modelleri**

    Üç algoritmayı uygulayacağız:
    1. Random Forest Regressor
    2. XGBoost Regressor
    3. LightGBM Regressor

    İlk olarak varsayılan veya temel parametrelerle modelleri çalıştıracağız.
11. **Classification – Sınıflandırma modelleri**

    Aynı üç algoritmanın sınıflandırma sürümlerini kullanacağız:
    1. Random Forest Classifier
    2. XGBoost Classifier
    3. LightGBM Classifier

    `num_orders` üzerinden Low, Medium ve High etiketleri oluşturacağız. Bu eşikleri eğitim döneminden belirleyip sabit tutacağız.
12. **Cross Validation – Çapraz doğrulama**
    - TimeSeriesSplit yaklaşımını inceleme.
    - Birden fazla eğitim ve doğrulama dönemi oluşturma.
    - Modellerin farklı dönemlerdeki performanslarını karşılaştırma.

    Önemli: Veriler çok sayıda kayıttan ve haftalardan oluştuğu için bölme işlemini hafta bazında yapacağız. Aynı haftanın kayıtları farklı fold'lara dağılmayacak.
13. **Hyperparameter Optimization – Hiperparametre optimizasyonu**

    Her model için uygun parametreleri araştıracağız.
    - RandomizedSearchCV
    - GridSearchCV
    - Parametre aralıklarının belirlenmesi.
    - En iyi parametrelerin seçilmesi.
    - Temel model ile optimize edilmiş modelin karşılaştırılması.

    Önce RandomizedSearchCV ile daha geniş bir arama yapıp gerekirse GridSearchCV ile daraltacağız.
14. **Model Evaluation – Model değerlendirme**

    Regresyon:
    - MAE
    - MSE
    - RMSE
    - RMSLE
    - R²

    Sınıflandırma:
    - Accuracy
    - Precision
    - Recall
    - F1-score
    - Confusion Matrix
    - Gerekirse ROC-AUC

    Modelleri kendi problem türleri içerisinde karşılaştıracağız.
15. **Model Interpretation – Model yorumlama**
    - Feature Importance.
    - Permutation Importance.
    - İsteğe bağlı SHAP analizi.
    - Tahminleri etkileyen önemli değişkenlerin incelenmesi.
16. **Final Results – Sonuçların sunulması**
    - Regresyonda en başarılı modelin seçilmesi.
    - Sınıflandırmada en başarılı modelin seçilmesi.
    - Gerçek ve tahmin edilen sipariş sayılarının karşılaştırılması.
    - Model performans grafiklerinin hazırlanması.
    - Hata analizi.
    - Sonuçların raporlanması.
17. **GitHub – Projenin yayınlanması**
    - Notebook dosyalarının düzenlenmesi.
    - README hazırlanması.
    - Kullanılan kütüphanelerin `requirements.txt` dosyasına eklenmesi.
    - Sonuç grafiklerinin eklenmesi.
    - Projenin GitHub'a yüklenmesi.

## Önerilen GitHub klasör yapısı

```plaintext
Food-Demand-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_Data_Understanding.ipynb
│   ├── 02_EDA.ipynb
│   ├── 03_Data_Cleaning.ipynb
│   ├── 04_Outlier_Analysis.ipynb
│   ├── 05_Feature_Engineering.ipynb
│   ├── 06_Data_Transformation.ipynb
│   ├── 07_Preprocessing.ipynb
│   ├── 08_Regression.ipynb
│   ├── 09_Classification.ipynb
│   ├── 10_Cross_Validation.ipynb
│   ├── 11_Hyperparameter_Tuning.ipynb
│   ├── 12_Model_Comparison.ipynb
│   └── 13_Model_Interpretation.ipynb
│
├── results/
├── models/
├── requirements.txt
└── README.md
```

## Nasıl ilerleyeceğiz?

Bence hepsini tek seferde kodlamaya çalışmayalım. Her aşamada:

1. Önce o aşamanın amacını açıklayacağım.
2. Yapacağımız işlemi ve neden yaptığımızı anlatacağım.
3. Kodları küçük adımlarla birlikte yazacağız.
4. Sonuçları yorumlayıp sonraki aşamaya geçeceğiz.

**İlk olarak veri setini indirip dosyaları inceleyerek başlayacağız.** Henüz model yazmayacağız; önce elimizdeki veriyi gerçekten tanıyacağız.
