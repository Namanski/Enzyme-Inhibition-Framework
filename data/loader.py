import os
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import train_test_split
import logging


logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

def get_bace_data():
    """
    Downloads the BACE dataset from MoleculeNet URLs in order.
    Returns the dataframe if successful.
    """
    urls = [
        "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/bace.csv",
        "https://raw.githubusercontent.com/deepchem/deepchem/master/deepchem/molnet/load_functions/bace_datasets/bace.csv"
    ]
    
    for url in urls:
        try:
            logging.info(f"Attempting to download from {url}")
            df = pd.read_csv(url)
            logging.info("Download successful.")
            return df
        except Exception as e:
            logging.warning(f"Failed to load from {url}: {e}")
            
    logging.error("All URLs failed. Please ensure internet connectivity or place the CSV locally.")
    return None

def process_and_split():
    df = get_bace_data()
    if df is None:
        return
    
    smiles_col = 'mol'
    target_col = 'Class'
    
    logging.info(f"Initial dataset shape: {df.shape}")
    logging.info(f"Initial class distribution:\n{df[target_col].value_counts(normalize=True).to_string()}")


    valid_indices = []
    for idx, row in df.iterrows():
        smiles = str(row[smiles_col])
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            valid_indices.append(idx)
            
    dropped_unparseable = len(df) - len(valid_indices)
    df_valid = df.loc[valid_indices].copy()
    logging.info(f"Dropped {dropped_unparseable} unparseable SMILES strings.")

    
    initial_valid_len = len(df_valid)
    df_valid = df_valid.drop_duplicates(subset=[smiles_col], keep='first')
    dropped_duplicates = initial_valid_len - len(df_valid)
    logging.info(f"Dropped {dropped_duplicates} duplicate molecules.")
    logging.info(f"Shape after cleaning: {df_valid.shape}")

    df_train, df_temp = train_test_split(
        df_valid, 
        test_size=0.30, 
        random_state=42, 
        stratify=df_valid[target_col]
    )
    
    df_val, df_test = train_test_split(
        df_temp, 
        test_size=0.50, 
        random_state=42, 
        stratify=df_temp[target_col]
    )

    logging.info(f"Train set shape: {df_train.shape} | Positive Class: {df_train[target_col].mean():.2%}")
    logging.info(f"Val set shape: {df_val.shape}   | Positive Class: {df_val[target_col].mean():.2%}")
    logging.info(f"Test set shape: {df_test.shape}  | Positive Class: {df_test[target_col].mean():.2%}")

    os.makedirs("outputs", exist_ok=True)
    df_train.to_csv("outputs/train.csv", index=False)
    df_val.to_csv("outputs/val.csv", index=False)
    df_test.to_csv("outputs/test.csv", index=False)
    logging.info("Saved stratified splits to outputs/ directory.")

if __name__ == "__main__":
    process_and_split()