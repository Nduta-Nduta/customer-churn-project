
import pandas as pd
import os

print("Loading dataset...")
df = pd.read_excel("data/churn.xlsx")

# ----------------------------
# Clean column names
# ----------------------------
df.columns = df.columns.str.strip()              # remove leading/trailing spaces
df.columns = df.columns.str.replace(' ', '_')   # replace spaces with underscores

print("\nCleaned column names:")
print(df.columns.tolist())

# ----------------------------
# Drop irrelevant columns
# ----------------------------
columns_to_drop = [
    'Customer_ID', 'Count', 'Country', 'State', 'City', 'Zip_Code',
    'Lat_LongLatitude', 'Latitude', 'Longitude',
    'Churn_Label', 'Churn_Reason', 'Churn_Score', 'CLTV'
]

df = df.drop(columns=columns_to_drop, errors='ignore')

print("\nColumns remaining for modeling:")
print(df.columns.tolist())

# ----------------------------
# Check for missing values
# ----------------------------
print("\nMissing values:")
print(df.isnull().sum())

# ----------------------------
# Handle 'Total Charges' column
# ----------------------------
df['Total_Charges'] = pd.to_numeric(df['Total_Charges'], errors='coerce')
df['Total_Charges'] = df['Total_Charges'].fillna(0)

# ----------------------------
# Encode categorical variables
# ----------------------------
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# ----------------------------
# Show final dataset info
# ----------------------------
print("\nFinal dataset shape (features + target):", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# ----------------------------
# Target distribution
# ----------------------------
print("\nChurn_Value distribution:")
print(df['Churn_Value'].value_counts())

# ----------------------------
# Save preprocessed dataset
# ----------------------------
# Ensure 'models' folder exists
os.makedirs("../models", exist_ok=True)

df.to_csv("../models/processed_churn.csv", index=False)
print("\nPreprocessed data saved to ../models/processed_churn.csv")