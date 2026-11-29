"""Data preparation and filtering for Section 5."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / 'data'

def load_predictions():
    p = pd.read_csv(DATA / 'predictions.csv')
    for col in ['input_timestamp', 'target_timestamp']:
        p[col] = pd.to_datetime(p[col], utc=True)
    return p.sort_values(['device', 'target_timestamp'])

def load_hourly(source=None):
    cols = ['device', 'timestamp', 'temp', 'humidity']
    if source is None:
        full = DATA / 'iot_cleaned.csv'
        if full.exists():
            source = full
    if source is None:
        hourly = pd.read_csv(DATA / 'hourly_sensor_data.csv', usecols=cols)
        hourly['timestamp'] = pd.to_datetime(hourly['timestamp'], utc=True)
        return hourly.sort_values(['device', 'timestamp']), True
    df = pd.read_csv(source, usecols=cols)
    df['timestamp'] = pd.to_datetime(df['timestamp'], utc=True, format='mixed')
    for col in ['temp','humidity']:
        df[col] = pd.to_numeric(df[col], errors='raise')
    df = df.dropna(subset=['device','timestamp'])
    if df.empty:
        raise ValueError('The uploaded dataset contains no valid timestamps and devices.')
    df['timestamp'] = df['timestamp'].dt.floor('h')
    hourly = df.groupby(['device','timestamp'], as_index=False)[['temp','humidity']].mean()
    return hourly.sort_values(['device','timestamp']), True

def select_rows(df, time_col, device, start, end):
    start = pd.Timestamp(start, tz='UTC')
    stop = pd.Timestamp(end, tz='UTC') + pd.Timedelta(days=1)
    result = df.loc[(df[time_col] >= start) & (df[time_col] < stop)]
    if device != 'ALL':
        result = result.loc[result['device'] == device]
    return result.copy()

def scores(p):
    if p.empty:
        return dict(n=0, mae=None, rmse=None, persistence_mae=None, persistence_rmse=None)
    err = p['actual_temp'] - p['predicted_temp']
    base = p['actual_temp'] - p['persistence_temp']
    return dict(n=len(p), mae=float(err.abs().mean()), rmse=float(np.sqrt((err**2).mean())),
                persistence_mae=float(base.abs().mean()), persistence_rmse=float(np.sqrt((base**2).mean())))
