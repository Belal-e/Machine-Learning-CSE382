import pandas as pd

def load_dataset(datafile):
    try:
        df = pd.read_csv(datafile)
        return df
    except Exception as e:
        print(f"Error loading {datafile}: {e}")
        return None