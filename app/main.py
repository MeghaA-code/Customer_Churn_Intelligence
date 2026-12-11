
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import joblib
from pathlib import Path
import mysql.connector
from dotenv import load_dotenv
import os

# 1. Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

# 2. Load trained ML model
MODEL_PATH = BASE_DIR / "models" / "best_churn_model.pkl"

model = joblib.load(MODEL_PATH)

print("Churn model loaded successfully!")

# 3. Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn risk",
    version="1.0"
)

# 4. Define Customer Input - ONLY ONCE
class CustomerInput(BaseModel):

    customerID: str = Field(min_length=1, max_length=20)

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=72)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# 5. MySQL connection function
def get_db_connection():

    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME")
    )


# 6. Home endpoint
@app.get("/")
def home():

    return {
        "message": "Customer Churn Prediction API is running!"
    }


# 7. Prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerInput):

    connection = None
    cursor = None

    try:

        # Get customer ID
        customer_id = customer.customerID

        # Convert input into dictionary
        customer_data = customer.model_dump()

        # Remove customer ID from ML features
        customer_data.pop("customerID")

        # Convert into DataFrame
        input_df = pd.DataFrame([customer_data])

        # Create TenureGroup
        input_df["TenureGroup"] = pd.cut(
            input_df["tenure"],
            bins=[-1, 12, 24, 48, 72],
            labels=[
                "New Customer",
                "Short Term",
                "Medium Term",
                "Long Term"
            ]
        )

        # Match training feature columns
        input_df = input_df[model.feature_names_in_]

        # Predict probability
        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        # Predict churn
        prediction = int(probability >= 0.50)

        # Assign risk level
        if probability >= 0.70:
            risk = "High"
        elif probability >= 0.40:
            risk = "Medium"
        else:
            risk = "Low"

        # Connect to MySQL
        connection = get_db_connection()

        cursor = connection.cursor()

        # Insert or update prediction
        query = """
        INSERT INTO customer_predictions (
            customerID,
            churn_probability,
            predicted_churn,
            risk_level
        )
        VALUES (%s, %s, %s, %s)

        ON DUPLICATE KEY UPDATE
            churn_probability = VALUES(churn_probability),
            predicted_churn = VALUES(predicted_churn),
            risk_level = VALUES(risk_level),
            prediction_date = CURRENT_TIMESTAMP
        """

        values = (
            customer_id,
            probability,
            prediction,
            risk
        )

        cursor.execute(query, values)

        connection.commit()

        # Return response
        return {
            "customerID": customer_id,
            "churn_probability": round(probability, 4),
            "predicted_churn": prediction,
            "risk_level": risk,
            "database_status": "Prediction saved successfully"
        }

    except Exception as error:

        if connection and connection.is_connected():
            connection.rollback()

        raise HTTPException(
            status_code=500,
            detail=f"Prediction or database error: {str(error)}"
        )

    finally:

        if cursor:
            cursor.close()

        if connection and connection.is_connected():
            connection.close()
