# NOTEBOOKS

This directory contains Jupyter/Colab notebooks for Snowflake DataScience projects.

## Purpose
This folder will house various data science notebooks covering:
- Data analysis with Snowflake
- Machine learning implementations
- Real-time hands-on projects
- Snowflake integration examples

## Project details:
- 1. Pricing Range Pridiction using Snowflake
- 2.
- 3.
- 4.
---

# 💎 Predicting Diamond Prices Inside Snowflake with XGBoost: From Raw Data to Real-Time Intelligence

**By Kumar Sivarajan · Senior Data + AI Architect**

---

## ✨ Introduction: Turning Data into Diamonds

In the world of analytics, raw data is like an uncut diamond — full of potential, but meaningless until refined.
With Snowflake’s **Snowpark for Python** and **XGBoost**, we can now *cut, polish, and price* our data *all inside the warehouse* — no external tools, no data leakage, no latency.

This post walks through a full end-to-end architecture for **Diamond Price Prediction** inside Snowflake:

1. A **dummy model** for testing and workflow validation.
2. A **production-grade XGBoost pipeline** for enterprise deployment.
3. SQL + Python UDFs for real-time scoring.
4. A full data flow from raw ingestion to Streamlit dashboards.

---

## 🧭 The Architecture at a Glance

Here’s how the entire ecosystem connects:

```
             ┌─────────────────────────────────────────────┐
             │                 Snowflake                   │
             │─────────────────────────────────────────────│
             │                                             │
             │  ┌──────────┐   ┌────────────┐   ┌────────┐ │
Raw CSV ---> │→>│ STAGE    │ →>│ DIAMOND_RAW│ →>│ CLEANED│ │
             │  └──────────┘   └────────────┘   └────────┘ │
             │         │               │              │    │
             │         ▼               ▼              ▼    │
             │   Snowpark Python   XGBoost Model   Joblib  │
             │   Training Script → diamond_xgb.pkl → Stage │
             │                                             │
             │        │                             ▲      │
             │        ▼                             │      │
             │  Python UDF: PREDICT_DIAMOND_PRICE_PROD     │
             │        │                             │      │
             │        ▼                             │      │
             │     Real-Time SQL Scoring + BI Dashboard    │
             │                                             │
             └─────────────────────────────────────────────┘
                             ▲
                             │
                  Streamlit + Snowflake Connector
                             │
                             ▼
                    Interactive Diamond Price App
```

---

## ⚙️ Step 1 — Data Ingestion and Preparation

You start with your dataset — say, the **Kaggle “Diamonds” dataset** — containing features like `carat`, `cut`, `color`, `clarity`, and `price`.

### SQL setup inside Snowflake:

```sql
CREATE OR REPLACE DATABASE ML_HOL_DB;
CREATE OR REPLACE SCHEMA ML_HOL_SCHEMA;
CREATE OR REPLACE STAGE MODEL_STAGE;

CREATE OR REPLACE TABLE DIAMOND_RAW (
    CARAT FLOAT,
    CUT STRING,
    COLOR STRING,
    CLARITY STRING,
    DEPTH FLOAT,
    TABLE_PCT FLOAT,
    PRICE FLOAT,
    X FLOAT,
    Y FLOAT,
    Z FLOAT
);

COPY INTO DIAMOND_RAW
FROM @MODEL_STAGE/diamonds.csv
FILE_FORMAT = (TYPE = 'CSV' SKIP_HEADER = 1);
```

At this point, your data is safely inside Snowflake — governed, queryable, and ready for model training.

---

## 🧠 Step 2 — Training a Dummy Model

Before going full-production, it’s smart to **test the Snowpark workflow** using a small dummy model.

```python
import pandas as pd, joblib
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

# Load sample dataset
df = pd.read_csv("diamonds_sample.csv")

# Encode categories and split
df['cut'] = df['cut'].astype('category').cat.codes
df['color'] = df['color'].astype('category').cat.codes
df['clarity'] = df['clarity'].astype('category').cat.codes

X = df.drop('price', axis=1)
y = df['price']

scaler = StandardScaler().fit(X)
X_scaled = scaler.transform(X)

model = LinearRegression().fit(X_scaled, y)

# Save model bundle
joblib.dump((model, scaler), "diamond_dummy_model.pkl")
```

Then upload to your Snowflake stage:

```sql
PUT file://diamond_dummy_model.pkl @ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE AUTO_COMPRESS=TRUE;
```

✅ This ensures Snowflake can load and use model files correctly before deploying the real model.

---

## 🚀 Step 3 — Train and Deploy XGBoost Production Model

Now that the pipeline is verified, we switch to **XGBoost** for real regression power.

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split

# Encode + scale as before
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2)

xgb_model = xgb.XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42
)
xgb_model.fit(X_train, y_train)

joblib.dump((xgb_model, scaler), "diamond_xgb_model.pkl")
```

Upload:

```sql
PUT file://diamond_xgb_model.pkl @ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE AUTO_COMPRESS=TRUE;
```

---

## 🧩 Step 4 — Create UDF for Real-Time Prediction

This is where the magic happens — bringing Python intelligence into SQL:

```sql
CREATE OR REPLACE FUNCTION PREDICT_DIAMOND_PRICE_PROD(
    CARAT FLOAT,
    CUT STRING,
    COLOR STRING,
    CLARITY STRING,
    DEPTH FLOAT,
    TABLE_PCT FLOAT,
    X FLOAT,
    Y FLOAT,
    Z FLOAT
)
RETURNS FLOAT
LANGUAGE PYTHON
RUNTIME_VERSION = '3.10'
PACKAGES = ('snowflake-snowpark-python','scikit-learn','xgboost','pandas','joblib')
HANDLER = 'predict'
AS
$$
import joblib, pandas as pd
from snowflake.snowpark import FileOperations

def predict(carat, cut, color, clarity, depth, table_pct, x, y, z):
    global model_bundle
    if "model_bundle" not in globals():
        file = FileOperations.open("@ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE/diamond_xgb_model.pkl")
        model_bundle = joblib.load(file)
    model, scaler = model_bundle

    cut_map = {'Fair':1,'Good':2,'Very Good':3,'Premium':4,'Ideal':5}
    color_map = {'J':1,'I':2,'H':3,'G':4,'F':5,'E':6,'D':7}
    clarity_map = {'I1':1,'SI2':2,'SI1':3,'VS2':4,'VS1':5,'VVS2':6,'VVS1':7,'IF':8}

    df = pd.DataFrame([{
        'CARAT': carat,
        'CUT': cut_map.get(cut, 0),
        'COLOR': color_map.get(color, 0),
        'CLARITY': clarity_map.get(clarity, 0),
        'DEPTH': depth,
        'TABLE_PCT': table_pct,
        'X': x,
        'Y': y,
        'Z': z
    }])

    scaled = scaler.transform(df)
    pred = float(model.predict(scaled)[0])
    return pred
$$;
```

Then test it:

```sql
SELECT ML_HOL_SCHEMA.PREDICT_DIAMOND_PRICE_PROD(
  1.0, 'Ideal', 'G', 'VS1', 61.5, 56.0, 6.5, 6.6, 4.1
);
```

---

## 📈 Step 5 — Visualize in Streamlit

A simple Streamlit app to query Snowflake and visualize predictions live:

```python
import streamlit as st
import snowflake.connector
import pandas as pd

conn = snowflake.connector.connect(
    authenticator='externalbrowser',
    account='<your_account>',
    warehouse='ML_HOL_WH',
    database='ML_HOL_DB',
    schema='ML_HOL_SCHEMA'
)

st.title("💎 Diamond Price Predictor")

carat = st.slider("Carat", 0.2, 5.0, 1.0)
cut = st.selectbox("Cut", ['Fair','Good','Very Good','Premium','Ideal'])
color = st.selectbox("Color", ['J','I','H','G','F','E','D'])
clarity = st.selectbox("Clarity", ['I1','SI2','SI1','VS2','VS1','VVS2','VVS1','IF'])

query = f"""
SELECT ML_HOL_SCHEMA.PREDICT_DIAMOND_PRICE_PROD({carat}, '{cut}', '{color}', '{clarity}', 61.5, 56.0, 6.5, 6.6, 4.1)
AS PRICE;
"""

if st.button("Predict"):
    result = pd.read_sql(query, conn)
    st.metric("Predicted Price (USD)", round(result['PRICE'][0], 2))
```

---

## 🧮 Step 6 — Governance, Retraining & Automation

You can automate retraining with **Snowflake Tasks** and **Stored Procedures**:

```sql
CREATE OR REPLACE PROCEDURE RETRAIN_DIAMOND_MODEL()
RETURNS STRING
LANGUAGE SQL
AS
$$
RETURN 'Retraining job triggered successfully';
$$;

CREATE OR REPLACE TASK RETRAIN_DIAMOND_TASK
WAREHOUSE = ML_HOL_WH
SCHEDULE = 'USING CRON 0 0 1 * * UTC'
AS
CALL RETRAIN_DIAMOND_MODEL();

ALTER TASK RETRAIN_DIAMOND_TASK RESUME;
```

This ensures your model evolves as your data does — fully within Snowflake’s ecosystem.

---

## 💡 Why XGBoost Shines Here

* Handles **non-linear pricing** patterns (carat-to-price curve).
* Robust to **skewed categorical encoding**.
* Built-in **regularization** prevents overfitting on limited datasets.
* **Fast, explainable, and Snowpark-compatible** — a trifecta for enterprise-grade ML.

---

## 🧠 Final Thought

> Diamonds are valued by cut, clarity, color, and carat.
> Data models are valued by clarity of design, scalability, and predictive power.
> XGBoost in Snowflake brings all three —
> **cutting through noise, clarifying patterns, and pricing value with precision.**

---

