import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)
    
    print(f"Dataset loaded: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
    df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
    df['Total Charges']= df['Total Charges'].fillna(df['Total Charges'].median())
    
    if 'Churn Label' in df.columns:
        churn_col = 'Churn Label'
    elif 'Churn' in df.columns:
        churn_col = 'Churn'
    elif 'churn' in df.columns:
        churn_col = 'churn'
    else:
        raise ValueError("No churn column found in dataset!")

    df[churn_col] = df[churn_col].map({'Yes': 1, 'No': 0})
    drop_cols = [
    'CustomerID',
    'Count',
    'Country',
    'State',
    'City',
    'Zip Code',
    'Lat Long',
    'Latitude',
    'Longitude'
]

    df.drop(columns=drop_cols, inplace=True, errors='ignore')

    leakage_cols = [
    'Churn Value',
    'Churn Score',
    'Churn Reason',
    'CLTV'   # also suspicious (future info)
]

    df.drop(columns=leakage_cols, inplace=True, errors='ignore')


    
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
    elif 'CustomerID' in df.columns:
        df.drop('CustomerID', axis=1, inplace=True)
    
    X = df.drop(churn_col, axis=1)
    y = df[churn_col]
    
    print(f"\nChurn distribution:")
    print(f"  No Churn (0): {(y == 0).sum()} ({(y == 0).mean():.2%})")
    print(f"  Churn (1): {(y == 1).sum()} ({(y == 1).mean():.2%})")
    
    X = pd.get_dummies(X, drop_first=True)
    
    print(f"\nFeatures after encoding: {X.shape[1]}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

if __name__ == '__main__':
    X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data('data/Telco_customer_churn.csv')
    
    print(f"\n{'='*60}")
    print("Preprocessing Summary")
    print(f"{'='*60}")
    print(f"Training set: {X_train.shape}")
    print(f"Test set: {X_test.shape}")
    print(f"Training churn rate: {y_train.mean():.2%}")
    print(f"Test churn rate: {y_test.mean():.2%}")