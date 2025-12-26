import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from sklearn.preprocessing import StandardScaler, LabelEncoder, PowerTransformer
from sklearn.model_selection import train_test_split


app = FastAPI(title="House Price Prediction API")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

df = pd.read_csv("data.csv")

df[['state', 'zip']] = df['statezip'].str.split(' ', expand=True)
df.drop(columns=['date', 'country', 'statezip', 'zip'], inplace=True, errors='ignore')


cat_cols = ['city', 'street', 'state']
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    label_encoders[col] = le


num_cols = ['waterfront','bathrooms','sqft_living','sqft_lot','floors','view','sqft_above','sqft_basement']


power = PowerTransformer()
df[num_cols] = power.fit_transform(df[num_cols])


for col in ['waterfront','view']:
    df[col] = np.log1p(df[col] - df[col].min() + 1)


scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])


X = df.drop(columns=['price'])
y = df['price']

X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)

model = xgb.XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42
)
model.fit(X_train, y_train)


default_values = {
    "city": int(df["city"].mode()[0]),
    "street": int(df["street"].mode()[0]),
    "state": int(df["state"].mode()[0])
}

class HouseInput(BaseModel):
    waterfront: float
    bathrooms: float
    sqft_living: float
    sqft_lot: float
    floors: float
    view: float
    sqft_above: float
    sqft_basement: float
    bedrooms: int
    condition: int
    yr_built: int
    yr_renovated: int


@app.get("/")
def home():
    return {"status": "API running"}

@app.post("/predict")
def predict_price(data: HouseInput):
    input_df = pd.DataFrame([data.dict()])


    for col, val in default_values.items():
        input_df[col] = val

  
    input_df = input_df[X.columns]


    input_df[num_cols] = power.transform(input_df[num_cols])
    for col in ['waterfront','view']:
        input_df[col] = np.log1p(input_df[col] - input_df[col].min() + 1)
    input_df[num_cols] = scaler.transform(input_df[num_cols])

    prediction = model.predict(input_df)
    return {"predicted_price": float(prediction[0])}
