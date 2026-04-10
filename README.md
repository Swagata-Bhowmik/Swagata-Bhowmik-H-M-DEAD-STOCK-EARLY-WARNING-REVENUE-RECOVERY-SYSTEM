# 🧥 H&M Dead Stock Early Warning & Revenue Recovery System

[![Python 3.12](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-red.svg)](https://streamlit.io/)
[![XGBoost](https://img.shields.io/badge/ML-XGBoost%20%2B%20LSTM-orange.svg)](https://xgboost.readthedocs.io/)
[![Build-Status](https://img.shields.io/badge/Status-100%25%20Complete-green.svg)]()

## 📊 Recovering Revenue-at-Risk using Multi-Stage Machine Learning

H&M designs and orders clothing 6 months before it reaches stores. However, without a reliable signal to detect underperforming products early in the season, slow sales velocity often leads to forced, deep markdowns that destroy margins.

**This repository implements a robust, 8-phase analytical pipeline that identifies "Dead Stock" candidates by Week 4 of their lifecycle, allowing managers to reclaim an estimated 15-20% of otherwise lost revenue.**

---

## 🚀 Key Project Capabilities

- **⚠️ Early Warning Signal (Week 4):** Predicts with **94% accuracy (AUC 0.94)** whether an article will fail or succeed based on its first 28 days of sales.
- **🔮 Markdown What-If Simulator:** An interactive command center where managers can simulate different intervention strategies (Delays vs. Discount Depth) to see real-time ROI.
- **🛍️ CRM Recovery Engine:** Matches high-risk, "at-risk" inventory to loyal, high-affinity customers using **Apriori Association Rules** and **RFM Scoring**.
- **📑 Executive reporting:** Automated PDF generation for weekly Monday morning strategic meetings.
- **🌐 Universal Data Mapper:** A "bring-your-own-data" interface to score external retail datasets using the H&M pre-trained intelligence models.

---

## 🛠️ The 8-Phase Analytical Architecture

### Phase 1: Data Foundations
Automated ingestion and memory-optimized merging of **31.7 Million transactions** with comprehensive article and customer metadata.

### Phase 2: Lifecycle Engineering
Engineering physics-based features like **Sales Momentum** (velocity) and **Acceleration** (rate of change) to capture the trend of a product's launch window.

### Phase 3: Behavioral Analysis (GMM)
Unsupervised clustering using **Gaussian Mixture Models** to segment products into 4 archetypes (e.g., "Breakout Hits" vs "Fading Stars").

### Phase 4: Anomaly Detection (Autoencoder)
A symmetric **Deep Neural Network (6-4-2 architecture)** trained strictly on "Normal" data to detect unusual failure signatures through reconstruction error.

### Phase 5: Ensemble Classification
A powerful, dual-headed **Hybrid Classifier** (60% XGBoost for metadata + 40% LSTM for temporal sequences) to deliver high-precision risk scores.

### Phase 6: Demand Forecasting
Secondary **LSTM Regression** model to predict exactly how many units will sell, achieving a **25.5% improvement** in accuracy over naive estimation.

### Phase 7: CRM & Targeting
Calculating **Market Basket Affinity** and customer LTV to generate personalized coupon values using the recovery formula.

### Phase 8: Strategic Deployment
The final conversion of all insights into a **Premium Streamlit Dashboard** for executive decision-making.

---

## 🏁 Getting Started

### 1. Prerequisites
- Python 3.12 or 3.13
- Required packages in `requirements.txt`

### 2. Installation
```bash
git clone https://github.com/your-username/hm-dead-stock-early-warning.git
cd hm-dead-stock-early-warning
pip install -r requirements.txt
```

### 3. Running the Engine
To process the data and re-train the models:
```bash
python main.py
```

### 4. Viewing the Dashboard
To launch the interactive Inventory Command Centre:
```bash
streamlit run app.py
```

---

## 📈 System Deliverables
| Deliverable | Location | Purpose |
| :--- | :--- | :--- |
| **Early Warning Results** | `Output/early_warning_results_v6.csv` | Master article-level risk scores and "Act-By" weeks. |
| **Personalized Coupons** | `Output/targeted_coupons.csv` | Customer-article pairs for marketing execution. |
| **Strategic Dashboard** | [Local Server] | Real-time simulation and intervention control. |
| **Analytical Audit** | `HM_Dead_Stock_Master_Report.md` | Deep-dive documentation for academic or stakeholder review. |

---

**Developed for H&M Inventory Management Optimization.**  
