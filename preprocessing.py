"""Reusable preprocessing template for supervised machine learning projects."""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_data(path):
    return pd.read_csv(path)

def basic_cleaning(df):
    df = df.copy()
    df = df.drop_duplicates()
    return df

def split_features_target(df, target_column):
    X = df.drop(columns=[target_column])
    y = df[target_column]
    return X, y

def split_data(X, y, test_size=0.2, random_state=42, stratify=None):
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

def scale_features(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler
