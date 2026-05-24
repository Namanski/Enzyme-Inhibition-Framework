import sys
import os
import pickle
import numpy as np
import pandas as pd


from descriptors import classical, quantum_inspired

def main():
    
    if len(sys.argv) < 2:
        print("\n❌ Error: Missing target chemical structure.")
        print("Usage: python predict.py \"<SMILES_STRING>\"\n")
        sys.exit(1)
        
    smiles_input = sys.argv[1]
    
    
    if not os.path.exists("outputs/augmented_model.pkl") or not os.path.exists("outputs/augmented_preprocessor.pkl"):
        print("\n❌ Error: Production framework state files missing from outputs/ folder.")
        print("Please train the pipeline first using the trainer script.\n")
        sys.exit(1)
        
    print(f"\nAnalyzing molecular architecture: {smiles_input}")
    
    try:
       
        feat_class = classical.compute_batch([smiles_input])
        feat_qi = quantum_inspired.compute_batch([smiles_input])
        X_raw = pd.concat([feat_class, feat_qi], axis=1)
        
        
        with open("outputs/augmented_preprocessor.pkl", "rb") as f:
            preprocessor = pickle.load(f)
        with open("outputs/augmented_model.pkl", "rb") as f:
            model = pickle.load(f)
        with open("outputs/augmented_features.pkl", "rb") as f:
            feature_order = pickle.load(f)
            
        
        X_aligned = X_raw[feature_order].values
        
        
        X_scaled = preprocessor['scaler'].transform(preprocessor['imputer'].transform(X_aligned))
        
        
        prob = float(model.predict_proba(X_scaled)[0, 1])
        prediction = int(model.predict(X_scaled)[0])
        
        
        print("-" * 50)
        print(f"Inhibitory Probability Estimate : {prob * 100:.2f}%")
        if prediction == 1:
            print("Structural Classification Result: ✅ ACTIVE ENZYME INHIBITOR")
        else:
            print("Structural Classification Result: ❌ INACTIVE / NON-INHIBITOR")
        print("-" * 50 + "\n")
        
    except Exception as e:
        print(f"\n❌ Pipeline Inference Failed: {str(e)}")
        print("Please verify your SMILES validation syntax string parameters.\n")
        sys.exit(1)

if __name__ == "__main__":
    main()