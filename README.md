# 💼 Developer Salary Negotiator

An AI-powered compensation analysis tool trained on real **Glassdoor salary data** (~1,500 data science roles). Enter your profile and instantly get a market-calibrated salary estimate, negotiation range, and actionable tips.

---

## ✨ Features

- 🔮 **ML Prediction** — GradientBoosting pipeline trained on combined Glassdoor datasets
- 📊 **Market Benchmarks** — Compare against P25 / P50 / P75 market percentiles
- 🏆 **Feature Importances** — See exactly which skills & factors drive salary
- 💡 **Negotiation Tips** — Personalised talking points for your offer discussion
- 🌗 **Premium Dark UI** — Glassmorphism design with a professional dark theme

---

## 🗂 Project Structure

```
developer-salary-negotiator/
├── data/
│   ├── raw_survey_data.csv        # Glassdoor salary data (cleaned)
│   └── eda_data.csv               # Additional EDA dataset
├── models/
│   ├── salary_equity_pipeline.pkl # Trained Scikit-Learn pipeline
│   ├── salary_meta.pkl            # Market percentile reference
│   └── feature_names.pkl         # Feature name list
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py      # Data cleaning & feature engineering
│   └── utils.py                   # Formatting & negotiation helpers
├── .streamlit/
│   └── config.toml                # Dark theme configuration
├── train_model.py                 # Model training script
├── app.py                         # Streamlit web application
├── requirements.txt               # Python dependencies
├── Procfile                       # Render deployment config
└── README.md
```

---

## 🚀 Quick Start (Local)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```
This generates the `.pkl` files in the `models/` directory.

### 3. Launch the App
```bash
streamlit run app.py
```
Visit **http://localhost:8501**

---

## ☁️ Deploy to Render (Free)

### Step-by-step:

1. **Push to GitHub** — commit your entire project folder to a GitHub repository
2. **Sign up at [render.com](https://render.com)** (free tier is sufficient)
3. **New Web Service** → Connect your GitHub repo
4. Configure:
   | Field | Value |
   |-------|-------|
   | **Environment** | Python 3 |
   | **Build Command** | `pip install -r requirements.txt && python train_model.py` |
   | **Start Command** | *(from Procfile automatically)* |
   | **Instance Type** | Free |

5. Click **Deploy** — Render handles the rest!

> **⚠️ Important**: The `models/` folder with `.pkl` files **must be committed to Git** (or re-generated at build time via the build command above). The build command trains the model during deployment so you don't need to commit large binary files.

---

## 📊 Dataset

The model is trained on Glassdoor job salary data containing:
- `avg_salary` — target variable (in $K)
- `python_yn`, `R_yn`, `spark`, `aws`, `excel` — binary skill flags
- `job_state`, `Size`, `Type of ownership`, `Sector` — company attributes
- `age`, `Rating` — company metadata

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| ML Model  | Scikit-Learn GradientBoostingRegressor |
| Pipeline  | Scikit-Learn `Pipeline` + `ColumnTransformer` |
| Web App   | Streamlit |
| Deployment | Render (free tier) |
| Data | Glassdoor Salary Dataset (Kaggle) |

---

## 📝 Notes

- Salary predictions are in **$K per year** units internally; displayed as full dollars in the UI
- Model uses **10-fold ±10% range** around point estimate for the negotiation band
- Feature importances are from the trained GradientBoosting model's `.feature_importances_`
