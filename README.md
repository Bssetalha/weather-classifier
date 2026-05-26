# 🌤️ Weather Condition Classification

> **Multi-class classification on Global Climate Dataset using Gaussian Naive Bayes**

---

## 📦 Dataset

| Property | Detail |
|----------|--------|
| **Name** | Global Weather & Climate Dataset |
| **Size** | ~2.5 GB (500,000 rows) |
| **Classes** | Sunny, Cloudy, Rainy, Stormy, Snowy |
| **Features** | 16 features (temperature, humidity, wind, pressure, etc.) |
| **Source** | [Kaggle Link](https://www.kaggle.com/datasets/guillemservera/global-daily-climate-data) |

---

## 📁 Project Structure

```
weather-classifier/
│
├── main.py                          # Full pipeline
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
├── LICENSE                          # MIT License
│
├── data/                            # Place weather_data.csv here
├── models/                          # Saved trained model
└── results/                         # Output graphs (8 PNG files)
    ├── confusion_matrix.png
    ├── class_distribution.png
    ├── precision_recall_f1.png
    ├── temperature_vs_humidity.png
    ├── wind_pressure_analysis.png
    ├── feature_correlation_heatmap.png
    ├── monthly_weather_distribution.png
    └── dashboard.png
```

---

## ⚙️ Setup & Run

```bash
# 1. Clone
git clone https://github.com/YOUR_USERNAME/weather-classifier.git
cd weather-classifier

# 2. Install
pip install -r requirements.txt

# 3. (Optional) Real dataset
# Download from Kaggle → save as data/weather_data.csv

# 4. Run
python main.py
```

---

## 🤖 Model — Gaussian Naive Bayes

| Parameter | Value |
|-----------|-------|
| Algorithm | Gaussian Naive Bayes |
| Var Smoothing | 1e-9 |
| Validation | 5-Fold Cross Validation |
| Assumption | Gaussian feature distribution |

---

## 📊 Results — 8 Graphs

| Graph | Description |
|-------|-------------|
| Confusion Matrix | Actual vs Predicted weather |
| Class Distribution | Bar + Pie of weather types |
| Precision/Recall/F1 | Per-class performance |
| Temp vs Humidity | Scatter by weather class |
| Wind & Pressure | Box + Violin plots |
| Feature Correlation | Heatmap of all features |
| Monthly Distribution | Stacked bar by month |
| Dashboard | Combined summary of all results |

---

## 📌 Assignment Steps

1. ✅ Dataset collected (Global Weather, ~2.5 GB)
2. ✅ Preprocessed (NaN removal, label encoding, scaling)
3. ✅ Dataset read & split (80/20 stratified)
4. ✅ Gaussian Naive Bayes Classifier implemented
5. ✅ Results produced in 8 graphs
6. ✅ Pushed to GitHub as open source

---

## 👤 Author

**[Your Name]** — `[Your Roll Number]`

---

## 📄 License

MIT License — Open Source
