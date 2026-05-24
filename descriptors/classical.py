import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, rdFingerprintGenerator

# Initialize the modern RDKit generator once at the module level for maximum speed
morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)

def compute_single(smiles):
    """
    Computes exactly 558 classical descriptors for a single SMILES string.
    Returns a numpy array of shape (558,) with dtype float32.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return np.zeros(558, dtype=np.float32)

        # 1. Lipinski & Drug-likeness (8 features)
        lipinski = [
            Descriptors.MolWt(mol),
            Descriptors.MolLogP(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.TPSA(mol),
            Descriptors.NumRotatableBonds(mol), 
            Descriptors.MolMR(mol),
            Descriptors.LabuteASA(mol)
        ]

        # 2. Structural Complexity (9 features)
        structural = [
            rdMolDescriptors.CalcNumRings(mol),
            rdMolDescriptors.CalcNumAromaticRings(mol),
            Descriptors.FractionCSP3(mol),
            rdMolDescriptors.CalcNumAtomStereoCenters(mol), 
            Descriptors.NumHeteroatoms(mol),
            Chem.GetFormalCharge(mol),
            Descriptors.NHOHCount(mol), 
            Descriptors.NOCount(mol), 
            Descriptors.RingCount(mol)
        ]

        # 3. RDKit 2D Panel (29 features)
        rdkit_2d = [
            Descriptors.Chi0(mol), Descriptors.Chi1(mol), Descriptors.Chi2n(mol), 
            Descriptors.Chi3n(mol), Descriptors.Chi4n(mol),
            Descriptors.Kappa1(mol), Descriptors.Kappa2(mol), Descriptors.Kappa3(mol),
            Descriptors.MaxAbsEStateIndex(mol), Descriptors.MinAbsEStateIndex(mol),
            Descriptors.Ipc(mol), Descriptors.BertzCT(mol), Descriptors.HallKierAlpha(mol), 
            Descriptors.qed(mol), Descriptors.MaxEStateIndex(mol), Descriptors.MinEStateIndex(mol),
            Descriptors.MaxPartialCharge(mol), Descriptors.MinPartialCharge(mol),
            Descriptors.FpDensityMorgan1(mol), Descriptors.FpDensityMorgan2(mol), 
            Descriptors.FpDensityMorgan3(mol), Descriptors.BalabanJ(mol), 
            Descriptors.PEOE_VSA1(mol), Descriptors.PEOE_VSA2(mol),
            Descriptors.SMR_VSA1(mol), Descriptors.SMR_VSA2(mol), 
            Descriptors.SlogP_VSA1(mol), Descriptors.SlogP_VSA2(mol), 
            Descriptors.NumAliphaticRings(mol)
        ]

        # 4. Morgan Fingerprint (512 bits) - MODERN API IMPLEMENTATION
        fp = morgan_gen.GetFingerprint(mol)
        morgan = np.array(fp, dtype=np.float32)

        # Combine all features (8 + 9 + 29 + 512 = 558)
        features = np.concatenate([lipinski, structural, rdkit_2d, morgan])
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        return features.astype(np.float32)

    except Exception:
        return np.zeros(558, dtype=np.float32)

def compute_batch(smiles_list):
    """Computes classical features for a list of SMILES strings safely."""
    results = [compute_single(s) for s in smiles_list]
    
    cols = (
        [f"Lipinski_{i}" for i in range(8)] +
        [f"Struct_{i}" for i in range(9)] +
        [f"RDKit2D_{i}" for i in range(29)] +
        [f"Morgan_{i}" for i in range(512)]
    )
    return pd.DataFrame(results, columns=cols)

if __name__ == "__main__":
    test_smiles = ["CC(=O)OC1=CC=CC=C1C(=O)O", "CCO"]
    df = compute_batch(test_smiles)
    print(f"Batch DataFrame Shape: {df.shape}")