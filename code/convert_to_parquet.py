"""Converts the four HAI 23.05 normal-operation CSV files to parquet for fast reuse.

Inputs: data/raw/hai-train*.csv
Outputs: data/raw/train*.parquet
Paper: data preparation.
"""
import pandas as pd
from paths import DATA
for i in range(1,5):
    df = pd.read_csv(f'{DATA}/raw/hai-train{i}.csv'); df['file']=i
    df.to_parquet(f'{DATA}/raw/train{i}.parquet')
print('ok')
