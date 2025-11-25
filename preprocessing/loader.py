# loader.py
import pandas as pd
from config.settings import INPUT_CSV


def load_csv():
    df = pd.read_csv(INPUT_CSV)
    return df
