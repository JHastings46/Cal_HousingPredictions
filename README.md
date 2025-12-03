# California House Price Prediction (Images + Tabular Data)

This project predicts California house prices using **two types of information**:

- **Tabular data** – bedrooms, bathrooms, square footage, and a numeric city code  
- **House images** – front-facing photos of each property  

I start with a simple baseline model and then move to deep learning, ending with a multimodal model that uses **both numbers and images** together.

---

## Goal

The main goal is to answer:

> Can we predict house prices better by combining property details with listing photos, instead of just using one or the other?

---

## Dataset

- Source: Kaggle – *House Prices and Images (SoCal)*  
- Size: **15,474 houses** in Southern California  
- Each row includes:
  - `image_id` (int64)
  - `street` (object)
  - `citi` (object)
  - `n_citi` (insta64/ city code)
  - `bed` (inta64)
  - `bath` (float64)
  - `sqft` (inta64)
  - `price` (inta64/target)

Images are:

- Color JPEGs
- Resized to `128 × 128 × 3`
- Pixel values scaled to `[0, 1]`

Tabular features are:

- Selected: `n_citi`, `bed`, `bath`, `sqft`
- Standardized with `StandardScaler`
- Target transformed with `log1p(price)` to reduce the impact of extreme high prices

---

##  Models

I build and compare three main models:

1. **Ridge Regression (Baseline)**
   - Uses only numeric features
   - Simple linear model on log-transformed prices

2. **Multilayer Perceptron (MLP)**
   - Deep learning model on the same numeric features
   - Captures non-linear relationships (e.g., how bed/bath/sqft interact)

3. **CNN + MLP (Multimodal Model)**
   - **CNN branch**: learns visual patterns from house images  
   - **MLP branch**: uses the cleaned numeric features  
   - The two branches are merged and trained together to predict log price

Models are evaluated with:

- **MAE** (Mean Absolute Error)  
- **MSE** (Mean Squared Error)  
- **R²** on a held-out test set

---

## 🔍 Exploratory Data Analysis (EDA)

Key checks before modeling:

- **Boxplots** for numeric features → showed strong right-skew in `sqft` and `price` (a few very large, expensive homes)
- **Histograms** before/after log-transforming `price` → log scale made the distribution much more balanced
- **Correlation heatmap** → confirmed that `sqft`, `bed`, and `bath` are all related to price
- **Image brightness distribution** → checked that images are reasonably balanced (not all too dark or too bright)

These steps helped confirm the data was clean, consistent, and ready for modeling.

---



