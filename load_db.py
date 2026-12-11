import pandas as pd
from sqlalchemy import create_engine
from utils import DB_URL

df = pd.read_csv("Telco-Customer-Churn.csv")
engine = create_engine(DB_URL)
df.to_sql("customers", engine, if_exists="replace", index=False)
print("Loaded", len(df), "rows into table `customers`")
