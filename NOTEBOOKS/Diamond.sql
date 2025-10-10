-- USE AS ACCOUNTADMIN OR ROLE WITH CREATE PRIVILEGES
USE ROLE ACCOUNTADMIN;

CREATE OR REPLACE WAREHOUSE DIAMOND_WH WAREHOUSE_SIZE='XSMALL' AUTO_SUSPEND=60 AUTO_RESUME=TRUE;
CREATE OR REPLACE DATABASE DIAMOND_ML_DB;
CREATE OR REPLACE SCHEMA DIAMOND_ML_DB.PUBLIC;
USE DATABASE DIAMOND_ML_DB;
USE SCHEMA PUBLIC;

-- File format & stage
CREATE OR REPLACE FILE FORMAT PUBLIC.CSVFORMAT TYPE='CSV' FIELD_OPTIONALLY_ENCLOSED_BY='"' SKIP_HEADER=1;
CREATE OR REPLACE STAGE PUBLIC.DIAMOND_STAGE FILE_FORMAT=PUBLIC.CSVFORMAT;

-- Upload diamond.csv to this stage via UI or SnowSQL PUT
-- Example:
-- PUT file:///Users/you/Downloads/diamond.csv @PUBLIC.DIAMOND_STAGE AUTO_COMPRESS=FALSE;

-- Base tables
CREATE OR REPLACE TABLE PUBLIC.DIAMOND_RAW (
col1 STRING, col2 STRING, col3 STRING, col4 STRING, col5 STRING,
col6 STRING, col7 STRING, col8 STRING, col9 STRING, col10 STRING
);


-- CREATE OR REPLACE TABLE PUBLIC.DIAMONDTABLE (
CREATE OR REPLACE TABLE PUBLIC.DIAMONDPRICE1 (
carat FLOAT,
cut STRING,
color STRING,
clarity STRING,
depth FLOAT,
table_pct FLOAT,
price FLOAT,
x FLOAT,
y FLOAT,
z FLOAT
);

-- Load CSV to raw then map to typed table
COPY INTO PUBLIC.DIAMOND_RAW
FROM @PUBLIC.DIAMOND_STAGE/diamond.csv
FILE_FORMAT=(FORMAT_NAME='PUBLIC.CSVFORMAT')
ON_ERROR='CONTINUE';

-- Load from raw to structured table
-- Load data from raw CSV table into structured DIAMONDTABLE
--INSERT INTO PUBLIC.DIAMONDTABLE (
INSERT INTO PUBLIC.DIAMONDPRICE1 (
    carat,
    cut,
    color,
    clarity,
    depth,
    table_pct,
    price,
    x,
    y,
    z
)
SELECT
    TRY_TO_NUMBER(col1) AS carat,
    col2 AS cut,
    col3 AS color,
    col4 AS clarity,
    TRY_TO_NUMBER(col5) AS depth,
    TRY_TO_NUMBER(col6) AS table_pct,
    TRY_TO_NUMBER(col7) AS price,
    TRY_TO_NUMBER(col8) AS x,
    TRY_TO_NUMBER(col9) AS y,
    TRY_TO_NUMBER(col10) AS z
FROM PUBLIC.DIAMOND_RAW
WHERE col1 IS NOT NULL;

-- Quick verify
--SELECT COUNT(*) AS rows_loaded, MIN(price) AS min_price, MAX(price) AS max_price FROM PUBLIC.DIAMONDTABLE;
SELECT COUNT(*) AS rows_loaded, MIN(price) AS min_price, MAX(price) AS max_price FROM PUBLIC.DIAMONDPRICE1;

CREATE OR REPLACE PROCEDURE diamond_trainer()
RETURNS STRING
LANGUAGE PYTHON
RUNTIME_VERSION = '3.8'
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib')
-- ... rest of the procedure definition


CREATE OR REPLACE PROCEDURE diamond_trainer()
RETURNS STRING
LANGUAGE PYTHON
RUNTIME_VERSION = '3.8'
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib')
-- ... rest of the procedure definition


-- Replace YOUR_DATABASE with the name of the database where the ML_MODELS stage is located

-- Ensure the context is correct before creating the stage
USE DATABASE DIAMOND_ML_DB; 
USE SCHEMA PUBLIC;

-- 1. Create the Stage for the Model Artifacts
-- This is an INTERNAL NAMED STAGE. This is where your Python training script's
-- PUT commands will place the final model and scaler files.
CREATE OR REPLACE STAGE PUBLIC.ML_MODELS;

DESCRIBE STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS;
-- If DESCRIBE fails, the stage doesn't exist at that path.

-- Assuming DIAMOND_ML_DB is your current database and PUBLIC is your current schema

-- 1. Grant Database/Schema Access (USAGE is correct here)
-- This ensures roles can see and navigate to the stage's location.
GRANT USAGE ON DATABASE DIAMOND_ML_DB TO ROLE PUBLIC;
GRANT USAGE ON SCHEMA PUBLIC TO ROLE PUBLIC;

-- 2. Grant Stage Access (READ/WRITE is correct here)
-- GRANT READ: Allows the Streamlit app's Snowpark session.file.get() to download the model.
-- GRANT WRITE: Allows your diamond_trainer procedure (if run as that role) to PUT files later (good practice).

-- Grant permissions to the PUBLIC role (Streamlit apps often rely on this)
GRANT READ ON STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS TO ROLE PUBLIC;
GRANT WRITE ON STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS TO ROLE PUBLIC;

-- Grant permissions to a highly-privileged role like ACCOUNTADMIN for management purposes
GRANT READ, WRITE ON STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS TO ROLE ACCOUNTADMIN;


LIST @ML_MODELS; 

PUT file:///tmp/diamond_model.pkl @ML_MODELS overwrite=true;


-- Assuming context: USE DATABASE DIAMOND_ML_DB; USE SCHEMA PUBLIC;

-- Assuming context: USE DATABASE DIAMOND_ML_DB; USE SCHEMA PUBLIC;

-- Assuming context: USE DATABASE DIAMOND_ML_DB; USE SCHEMA PUBLIC;

CREATE OR REPLACE PROCEDURE DIAMOND_TRAINER_AND_STAGE_SAVER()
RETURNS VARCHAR
LANGUAGE PYTHON
RUNTIME_VERSION = '3.9' -- <--- CHANGED FROM '3.8' TO '3.9'
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib')
HANDLER = 'main' 
AS
$$
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import warnings
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

def main(session: Session):
    # --- Step 1: Data Loading and Preparation ---
    try:
        df = session.table("PUBLIC.DIAMONDPRICE1")
    except Exception as e:
        return f"ERROR: Failed to load DIAMONDPRICE1. {e}"

    # Rename columns to lowercase for Pandas compatibility
    df = df.select([col(c).alias(c.lower()) for c in df.columns])

    # --- Step 2: Feature Engineering ---
    clean = (
        df.filter(col("price").is_not_null())
          .filter(col("carat").is_not_null())
          .filter((col("x") > 0) & (col("y") > 0) & (col("z") > 0))
          .with_column("volume", col("x") * col("y") * col("z"))
    )

    # Mapping categorical values (ensure they are saved as temp tables for the join)
    cut_map = [("Fair",1),("Good",2),("Very Good",3),("Premium",4),("Ideal",5)]
    color_map = [("D",7),("E",6),("F",5),("G",4),("H",3),("I",2),("J",1)]
    clarity_map = [("IF",8),("VVS1",7),("VVS2",6),("VS1",5),("VS2",4),("SI1",3),("SI2",2)]

    session.create_dataframe(cut_map, schema=["cut","cut_score"]).write.mode("overwrite").save_as_table("CUT_MAP")
    session.create_dataframe(color_map, schema=["color","color_score"]).write.mode("overwrite").save_as_table("COLOR_MAP")
    session.create_dataframe(clarity_map, schema=["clarity","clarity_score"]).write.mode("overwrite").save_as_table("CLARITY_MAP")

    clean = (clean.join(session.table("CUT_MAP"), "cut")
                  .join(session.table("COLOR_MAP"), "color")
                  .join(session.table("CLARITY_MAP"), "clarity")
                  .drop("cut", "color", "clarity")
                  .rename({"cut_score":"cut","color_score":"color","clarity_score":"clarity"}))

    clean.write.mode("overwrite").save_as_table("DIAMONDS_FEATURES")

    # --- Step 3: Model training ---
    pdf = clean.to_pandas().dropna()
    
    # Check casing for 'price' (Fix for previous KeyError)
    if 'price' in pdf.columns:
        price_col = 'price'
        X_cols = ["carat","cut","color","clarity","depth","table_pct","x","y","z","volume"] 
    else:
        price_col = 'PRICE'
        X_cols = ["CARAT","CUT","COLOR","CLARITY","DEPTH","TABLE_PCT","X","Y","Z","VOLUME"] 
        
    pdf["log_price"] = np.log1p(pdf[price_col]) 

    X = pdf[X_cols]
    y = pdf["log_price"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    scaler = StandardScaler()
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

    # Suppress glibc warning which occurs during the fit/import phase
    warnings.filterwarnings("ignore", category=FutureWarning, module='xgboost')

    model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, objective="reg:squarederror", random_state=42)
    model.fit(X_train_s,y_train)

    # --- Step 4: Save Artifacts to Stage ---
    model_path = "/tmp/diamond_model.pkl"
    scaler_path = "/tmp/diamond_scaler.pkl"
    
    # Save locally in the procedure's runtime environment
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    stage_path = "@DIAMOND_ML_DB.PUBLIC.ML_MODELS"
    
    # PUT files from local /tmp to the Stage
    session.file.put(model_path, stage_path, auto_compress=False, overwrite=True)
    session.file.put(scaler_path, stage_path, auto_compress=False, overwrite=True)

    # Evaluation for output message
    preds = np.expm1(model.predict(X_test_s))
    actuals = np.expm1(y_test)
    mae = mean_absolute_error(actuals,preds)

    return f"Model trained (MAE: {mae:.2f}) and artifacts successfully saved to {stage_path}"

$$;

-- EXECUTE THE STORED PROCEDURE
CALL DIAMOND_TRAINER_AND_STAGE_SAVER();


-- Ensure context is set before executing
USE DATABASE DIAMOND_ML_DB; 
USE SCHEMA PUBLIC;

CREATE OR REPLACE PROCEDURE DIAMOND_TRAINER_AND_STAGE_SAVER()
RETURNS VARCHAR
LANGUAGE PYTHON
RUNTIME_VERSION = '3.9' -- Corrected runtime version
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib')
HANDLER = 'main' -- Specifies the entry point function
AS
$$
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import warnings
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

def main(session: Session):
    # --- Step 1: Data Loading and Preparation ---
    try:
        df = session.table("PUBLIC.DIAMONDPRICE1")
    except Exception as e:
        return f"ERROR: Failed to load DIAMONDPRICE1. {e}"

    # Rename columns to lowercase for Pandas compatibility
    df = df.select([col(c).alias(c.lower()) for c in df.columns])

    # --- Step 2: Feature Engineering ---
    clean = (
        df.filter(col("price").is_not_null())
          .filter(col("carat").is_not_null())
          .filter((col("x") > 0) & (col("y") > 0) & (col("z") > 0))
          .with_column("volume", col("x") * col("y") * col("z"))
    )

    # Mapping categorical values 
    cut_map = [("Fair",1),("Good",2),("Very Good",3),("Premium",4),("Ideal",5)]
    color_map = [("D",7),("E",6),("F",5),("G",4),("H",3),("I",2),("J",1)]
    clarity_map = [("IF",8),("VVS1",7),("VVS2",6),("VS1",5),("VS2",4),("SI1",3),("SI2",2)]

    session.create_dataframe(cut_map, schema=["cut","cut_score"]).write.mode("overwrite").save_as_table("CUT_MAP")
    session.create_dataframe(color_map, schema=["color","color_score"]).write.mode("overwrite").save_as_table("COLOR_MAP")
    session.create_dataframe(clarity_map, schema=["clarity","clarity_score"]).write.mode("overwrite").save_as_table("CLARITY_MAP")

    clean = (clean.join(session.table("CUT_MAP"), "cut")
                  .join(session.table("COLOR_MAP"), "color")
                  .join(session.table("CLARITY_MAP"), "clarity")
                  .drop("cut", "color", "clarity")
                  .rename({"cut_score":"cut","color_score":"color","clarity_score":"clarity"}))

    clean.write.mode("overwrite").save_as_table("DIAMONDS_FEATURES")

    # --- Step 3: Model training ---
    pdf = clean.to_pandas().dropna()
    
    # Check casing for 'price' 
    if 'price' in pdf.columns:
        price_col = 'price'
        X_cols = ["carat","cut","color","clarity","depth","table_pct","x","y","z","volume"] 
    else:
        price_col = 'PRICE'
        X_cols = ["CARAT","CUT","COLOR","CLARITY","DEPTH","TABLE_PCT","X","Y","Z","VOLUME"] 
        
    pdf["log_price"] = np.log1p(pdf[price_col]) 

    X = pdf[X_cols]
    y = pdf["log_price"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    scaler = StandardScaler()
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

    # Suppress glibc warning which occurs during the fit/import phase
    warnings.filterwarnings("ignore", category=FutureWarning, module='xgboost')

    model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, objective="reg:squarederror", random_state=42)
    model.fit(X_train_s,y_train)

    # --- Step 4: Save Artifacts to Stage (CORRECT LOGIC) ---
    model_path = "/tmp/diamond_model.pkl"
    scaler_path = "/tmp/diamond_scaler.pkl"
    
    # 1. Save locally in the procedure's runtime environment
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    # 2. Use Snowpark's session.file.put() to transfer from /tmp to the Stage
    stage_path = "@DIAMOND_ML_DB.PUBLIC.ML_MODELS"
    
    # THIS IS THE CORRECT, MODIFIED LOGIC YOU ARE ASKING FOR (already in the code)
    session.file.put(model_path, stage_path, auto_compress=False, overwrite=True)
    session.file.put(scaler_path, stage_path, auto_compress=False, overwrite=True)

    # Evaluation for output message
    preds = np.expm1(model.predict(X_test_s))
    actuals = np.expm1(y_test)
    mae = mean_absolute_error(actuals,preds)

    return f"Model trained (MAE: {mae:.2f}) and artifacts successfully saved to {stage_path}"

$$;

-- EXECUTE THE STORED PROCEDURE
CALL DIAMOND_TRAINER_AND_STAGE_SAVER();


LIST @DIAMOND_ML_DB.PUBLIC.ML_MODELS;


-- Set the context 
USE DATABASE DIAMOND_ML_DB; 
USE SCHEMA PUBLIC;
USE WAREHOUSE DIAMOND_WH; 

-- 1. Create the Stage for the Model Artifacts (ML_MODELS)
CREATE OR REPLACE STAGE PUBLIC.ML_MODELS;

-- 2. Grant Permissions 
GRANT USAGE ON DATABASE DIAMOND_ML_DB TO ROLE PUBLIC;
GRANT USAGE ON SCHEMA PUBLIC TO ROLE PUBLIC;
GRANT READ ON STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS TO ROLE PUBLIC;
GRANT WRITE ON STAGE DIAMOND_ML_DB.PUBLIC.ML_MODELS TO ROLE PUBLIC;

--------------------------------------------------------------------------------------------------
-- 3. Stored Procedure: TRAIN MODEL AND SAVE TO STAGE
-- Uses Python 3.9 and correctly saves artifacts to the 'ml_models' subdirectory.
CREATE OR REPLACE PROCEDURE DIAMOND_TRAINER_AND_STAGE_SAVER()
RETURNS VARCHAR
LANGUAGE PYTHON
RUNTIME_VERSION = '3.9' 
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'numpy', 'scikit-learn', 'xgboost', 'joblib')
HANDLER = 'main' 
AS
$$
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os
import warnings
from snowflake.snowpark import Session
from snowflake.snowpark.functions import col
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

def main(session: Session):
    # --- Data Loading and Preparation ---
    df = session.table("PUBLIC.DIAMONDPRICE1")
    df = df.select([col(c).alias(c.lower()) for c in df.columns])

    clean = (
        df.filter(col("price").is_not_null())
          .filter(col("carat").is_not_null())
          .filter((col("x") > 0) & (col("y") > 0) & (col("z") > 0))
          .with_column("volume", col("x") * col("y") * col("z"))
    )

    cut_map = [("Fair",1),("Good",2),("Very Good",3),("Premium",4),("Ideal",5)]
    color_map = [("D",7),("E",6),("F",5),("G",4),("H",3),("I",2),("J",1)]
    clarity_map = [("IF",8),("VVS1",7),("VVS2",6),("VS1",5),("VS2",4),("SI1",3),("SI2",2)]

    session.create_dataframe(cut_map, schema=["cut","cut_score"]).write.mode("overwrite").save_as_table("CUT_MAP")
    session.create_dataframe(color_map, schema=["color","color_score"]).write.mode("overwrite").save_as_table("COLOR_MAP")
    session.create_dataframe(clarity_map, schema=["clarity","clarity_score"]).write.mode("overwrite").save_as_table("CLARITY_MAP")

    clean = (clean.join(session.table("CUT_MAP"), "cut")
                  .join(session.table("COLOR_MAP"), "color")
                  .join(session.table("CLARITY_MAP"), "clarity")
                  .drop("cut", "color", "clarity")
                  .rename({"cut_score":"cut","color_score":"color","clarity_score":"clarity"}))

    clean.write.mode("overwrite").save_as_table("DIAMONDS_FEATURES")

    # --- Model Training ---
    pdf = clean.to_pandas().dropna()
    
    if 'price' in pdf.columns:
        price_col = 'price'
        X_cols = ["carat","cut","color","clarity","depth","table_pct","x","y","z","volume"] 
    else:
        price_col = 'PRICE'
        X_cols = ["CARAT","CUT","COLOR","CLARITY","DEPTH","TABLE_PCT","X","Y","Z","VOLUME"] 
        
    pdf["log_price"] = np.log1p(pdf[price_col]) 

    X = pdf[X_cols]
    y = pdf["log_price"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
    scaler = StandardScaler()
    X_train_s, X_test_s = scaler.fit_transform(X_train), scaler.transform(X_test)

    warnings.filterwarnings("ignore", category=FutureWarning, module='xgboost')

    model = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, objective="reg:squarederror", random_state=42)
    model.fit(X_train_s,y_train)

    # --- Save Artifacts to Stage ---
    model_path = "/tmp/diamond_model.pkl"
    scaler_path = "/tmp/diamond_scaler.pkl"
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    
    # Save path on stage must match the retrieval path in Streamlit (Stage/ml_models)
    stage_path = "@DIAMOND_ML_DB.PUBLIC.ML_MODELS/ml_models" 
    
    session.file.put(model_path, stage_path, auto_compress=False, overwrite=True)
    session.file.put(scaler_path, stage_path, auto_compress=False, overwrite=True)

    preds = np.expm1(model.predict(X_test_s))
    actuals = np.expm1(y_test)
    mae = mean_absolute_error(actuals,preds)

    return f"Model trained (MAE: {mae:.2f}) and artifacts successfully saved to {stage_path}"

$$;

--------------------------------------------------------------------------------------------------
-- 4. Execute the Training Procedure
CALL DIAMOND_TRAINER_AND_STAGE_SAVER();

USE SCHEMA DIAMOND_ML_DB.PUBLIC;

SHOW USER FUNCTIONS LIKE 'PREDICT_DIAMOND_PRICE';

SHOW USER FUNCTIONS LIKE 'PREDICT_DIAMOND_PRICE' IN ACCOUNT;


--Create the Prediction UDF (Snowpark Python)
--This one predicts diamond price using a simple trained model (you can -----later replace it with your trained regression model, e.g., from -------
--sklearn.linear_model.LinearRegression).

---Run this in your Snowflake Worksheet or Snowpark session:

CREATE OR REPLACE FUNCTION PUBLIC.PREDICT_DIAMOND_PRICE(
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
HANDLER = 'predict'
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'scikit-learn')
AS
$$
import pandas as pd
from sklearn.linear_model import LinearRegression

# For demo — define a basic model trained on prior data (can be replaced with persisted coefficients)
def predict(carat, cut, color, clarity, depth, table_pct, x, y, z):
    # Simple numeric encoding (replace with your proper preprocessing logic)
    cut_map = {'Fair':1, 'Good':2, 'Very Good':3, 'Premium':4, 'Ideal':5}
    color_map = {'J':1, 'I':2, 'H':3, 'G':4, 'F':5, 'E':6, 'D':7}
    clarity_map = {'I1':1, 'SI2':2, 'SI1':3, 'VS2':4, 'VS1':5, 'VVS2':6, 'VVS1':7, 'IF':8}

    X = pd.DataFrame([{
        'carat': carat,
        'cut': cut_map.get(cut, 0),
        'color': color_map.get(color, 0),
        'clarity': clarity_map.get(clarity, 0),
        'depth': depth,
        'table': table_pct,
        'x': x,
        'y': y,
        'z': z
    }])

    # Fake mini model — coefficients roughly aligned to diamond pricing behavior
    coef = [5000, 100, 200, 250, 10, 5, 50, 50, 40]
    intercept = 300
    price_pred = float(intercept + sum(X.iloc[0][col] * c for col, c in zip(X.columns, coef)))
    return price_pred
$$;

--Step 2. Validate the Function Works
--Test the UDF in Snowflake:

SELECT 
    CARAT, CUT, COLOR, CLARITY, 
    PUBLIC.PREDICT_DIAMOND_PRICE(CARAT, CUT, COLOR, CLARITY, DEPTH, TABLE_PCT, X, Y, Z) AS PREDICTED_PRICE
FROM PUBLIC.DIAMONDPRICE1
LIMIT 5;



----
-- Automated Reporting using Proudction Grade ML models 
--
-- Step 1: Set the correct role
USE ROLE ACCOUNTADMIN;

-- Step 2: Create a dedicated ML project DB and schema
CREATE OR REPLACE DATABASE ML_HOL_DB;
CREATE OR REPLACE SCHEMA ML_HOL_DB.ML_HOL_SCHEMA;

-- Step 3: Create a warehouse for model execution
CREATE OR REPLACE WAREHOUSE ML_HOL_WH
  WITH WAREHOUSE_SIZE = 'MEDIUM'
  AUTO_SUSPEND = 60
  AUTO_RESUME = TRUE
  INITIALLY_SUSPENDED = TRUE;

-- Step 4: Switch context to your ML schema
USE DATABASE ML_HOL_DB;
USE SCHEMA ML_HOL_SCHEMA;
USE WAREHOUSE ML_HOL_WH;


CREATE OR REPLACE STAGE ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE
COMMENT = 'Stage for diamond pricing model artifacts';

LIST @ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE;


CREATE OR REPLACE STAGE ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE;

SHOW STAGES IN SCHEMA ML_HOL_DB.ML_HOL_SCHEMA;

LIST @ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE;

-- RUN THIS ENTIRE BLOCK IN A SNOWFLAKE SQL WORKSHEET

CREATE OR REPLACE FUNCTION ML_HOL_DB.ML_HOL_SCHEMA.PREDICT_DIAMOND_PRICE (
    CARAT FLOAT,
    CUT INT,
    COLOR INT,
    CLARITY INT,
    DEPTH FLOAT,
    TABLE_PCT FLOAT,
    X FLOAT,
    Y FLOAT,
    Z FLOAT
)
RETURNS FLOAT
LANGUAGE PYTHON
RUNTIME_VERSION = '3.10'
PACKAGES = ('snowflake-snowpark-python', 'pandas', 'joblib', 'numpy', 'xgboost', 'scikit-learn')
IMPORTS = ('@ML_HOL_DB.ML_HOL_SCHEMA.MODEL_STAGE/diamond_xgb_model.pkl.gz')
HANDLER = 'predict_handler' -- This MUST match the function name below
COMMENT = 'Predicts diamond price using XGBoost model loaded from a stage.'
AS
$$
import numpy as np
import joblib
import pandas as pd
import sys
import warnings
import os

# --- Global Artifact Management ---
# Global variable to hold the model/scaler tuple (cached for performance)
GLOBAL_MODEL_ARTIFACTS = None 
MODEL_FILE = 'diamond_xgb_model.pkl.gz'

def load_model_artifacts():
    """Loads the model and scaler artifact only once per worker."""
    global GLOBAL_MODEL_ARTIFACTS
    
    # Load and cache artifacts if they haven't been loaded yet
    if GLOBAL_MODEL_ARTIFACTS is None:
        warnings.filterwarnings("ignore", category=FutureWarning, message="Your system has an old version of glibc")
        
        # Determine the location of the imported file
        import_dir = sys._MEIPASS if hasattr(sys, '_MEIPASS') else os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(import_dir, MODEL_FILE)
        
        try:
            # Load the model and scaler (joblib handles .gz)
            GLOBAL_MODEL_ARTIFACTS = joblib.load(model_path)
        except Exception as e:
            raise RuntimeError(f"Failed to load model from {model_path}. Error: {e}")
            
    return GLOBAL_MODEL_ARTIFACTS

# --- UDF HANDLER FUNCTION (Must be top-level) ---
def predict_handler(carat, cut, color, clarity, depth, table_pct, x, y, z):
    """
    The main UDF handler that performs prediction.
    Its name must match the HANDLER='predict_handler' argument.
    """
    
    # 1. Load artifacts (uses cached objects after the first call)
    model, scaler = load_model_artifacts()

    # 2. Prepare input data
    feature_columns = ["CARAT", "CUT", "COLOR", "CLARITY", "DEPTH", "TABLE_PCT", "X", "Y", "Z"]
    
    # Create the input data array and DataFrame
    input_data = np.array([[carat, cut, color, clarity, depth, table_pct, x, y, z]])
    df_input = pd.DataFrame(input_data, columns=feature_columns)

    # 3. Scale the input data
    scaled_input = scaler.transform(df_input)

    # 4. Predict the price and return
    price = model.predict(scaled_input)[0]
    
    return float(price)
$$;


