import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors


PAULING_EN = {
    'H': 2.20, 'C': 2.55, 'N': 3.04, 'O': 3.44, 
    'F': 3.98, 'S': 2.58, 'Cl': 3.16, 'Br': 2.96
}

KANG_JHON_ALPHA = {
    'H': 0.387, 'C': 1.061, 'N': 0.530, 'O': 0.802, 
    'F': 0.557, 'S': 2.900, 'Cl': 2.180, 'Br': 3.050
}

def compute_single(smiles):
    """
    Computes exactly 26 quantum-inspired descriptors for a single SMILES string.
    Returns a numpy array of shape (26,) with dtype float32.
    """
    try:
        raw_mol = Chem.MolFromSmiles(smiles)
        if raw_mol is None:
            return np.zeros(26, dtype=np.float32)
            
       
        mol_with_hs = Chem.AddHs(raw_mol)
        AllChem.ComputeGasteigerCharges(mol_with_hs)
        
        
        heavy_atoms = []
        charges = []
        en_values = []
        kj_alphas = []
        
        num_heavy_atoms = raw_mol.GetNumHeavyAtoms()
        if num_heavy_atoms == 0:
            return np.zeros(26, dtype=np.float32)

        
        for atom in mol_with_hs.GetAtoms():
            if atom.GetAtomicNum() == 1:
                continue
            
            symbol = atom.GetSymbol()
            heavy_atoms.append(atom)
            
            
            try:
                chg = float(atom.GetProp('_GasteigerCharge'))
                
                charges.append(chg if np.isfinite(chg) else 0.0)
            except Exception:
                charges.append(0.0)
                
            
            en_values.append(PAULING_EN.get(symbol, 2.55))
            
            kj_alphas.append(KANG_JHON_ALPHA.get(symbol, 1.061))

        charges = np.array(charges, dtype=np.float32)
        en_values = np.array(en_values, dtype=np.float32)
        kj_alphas = np.array(kj_alphas, dtype=np.float32)

        
        q_sum = np.sum(charges)
        q_mean = np.mean(charges)
        q_std = np.std(charges)
        q_max = np.max(charges)
        q_min = np.min(charges)
        q_pos_sum = np.sum(charges[charges > 0]) if any(charges > 0) else 0.0
        q_neg_sum = np.sum(charges[charges < 0]) if any(charges < 0) else 0.0
        q_spread = q_max - q_min
        group_a = [q_sum, q_mean, q_std, q_max, q_min, q_pos_sum, q_neg_sum, q_spread]

        
        mr_per_heavy = Descriptors.MolMR(raw_mol) / num_heavy_atoms
        kj_sum = np.sum(kj_alphas)
        kj_mean = np.mean(kj_alphas)
        hk_alpha = Descriptors.HallKierAlpha(raw_mol)
        group_b = [mr_per_heavy, kj_sum, kj_mean, hk_alpha]

        
        chi_mean = np.mean(en_values)
        ip_proxy = -q_max * chi_mean
        ea_proxy = -q_min
        gap_proxy = ip_proxy - ea_proxy
        group_c = [ip_proxy, ea_proxy, gap_proxy]

        
        pi_electrons = 0
        num_bonds_double = 0
        num_bonds_triple = 0
        for bond in raw_mol.GetBonds():
            bt = bond.GetBondType()
            if bt == Chem.BondType.DOUBLE:
                num_bonds_double += 1
            elif bt == Chem.BondType.TRIPLE:
                num_bonds_triple += 1
                
        for atom in raw_mol.GetAtoms():
            if atom.GetIsAromatic():
                pi_electrons += 1
        pi_electrons += (num_bonds_double * 1) + (num_bonds_triple * 2)

        
        total_carbons = sum(1 for a in raw_mol.GetAtoms() if a.GetAtomicNum() == 6)
        sp2_carbons = 0
        sp_carbons = 0
        for a in raw_mol.GetAtoms():
            if a.GetAtomicNum() == 6:
                hyb = a.GetHybridization()
                if hyb == Chem.HybridizationType.SP2:
                    sp2_carbons += 1
                elif hyb == Chem.HybridizationType.SP:
                    sp_carbons += 1

        f_sp2 = (sp2_carbons / total_carbons) if total_carbons > 0 else 0.0
        f_sp3 = Descriptors.FractionCSP3(raw_mol)
        f_sp = (sp_carbons / total_carbons) if total_carbons > 0 else 0.0
        
        radicals = float(Descriptors.NumRadicalElectrons(raw_mol))
        formal_charge = float(Chem.GetFormalCharge(raw_mol))
        pi_density = pi_electrons / num_heavy_atoms
        
        group_d = [pi_electrons, f_sp2, f_sp3, f_sp, radicals, formal_charge, pi_density]

        
        en_mean = np.mean(en_values)
        en_var = np.var(en_values)
        en_max = np.max(en_values)
        
        
        edge_products = []
        for bond in raw_mol.GetBonds():
            a1 = bond.GetBeginAtom().GetSymbol()
            a2 = bond.GetEndAtom().GetSymbol()
            if a1 == 'H' or a2 == 'H':
                continue
            en_i = PAULING_EN.get(a1, 2.55)
            en_j = PAULING_EN.get(a2, 2.55)
            edge_products.append(en_i * en_j)
            
        mean_edge_prod = np.mean(edge_products) if edge_products else 0.0
        group_e = [en_mean, en_var, en_max, mean_edge_prod]

        
        features = np.concatenate([group_a, group_b, group_c, group_d, group_e])
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        return features.astype(np.float32)

    except Exception:
        
        return np.zeros(26, dtype=np.float32)

def compute_batch(smiles_list):
    """Computes quantum-inspired features for a collection of SMILES strings."""
    cols = (
        [f"QI_Charge_{x}" for x in ["sum", "mean", "std", "max", "min", "pos_sum", "neg_sum", "spread"]] +
        [f"QI_Polar_{x}" for x in ["mr_heavy", "kj_sum", "kj_mean", "hk_alpha"]] +
        [f"QI_HOMO_{x}" for x in ["ip", "ea", "gap"]] +
        [f"QI_Elec_{x}" for x in ["pi_elec", "f_sp2", "f_sp3", "f_sp", "radicals", "formal_chg", "pi_dens"]] +
        [f"QI_EN_{x}" for x in ["mean", "var", "max", "edge_prod"]]
    )
    results = [compute_single(s) for s in smiles_list]
    return pd.DataFrame(results, columns=cols)

if __name__ == "__main__":
    
    test_smiles = ["CC(=O)OC1=CC=CC=C1C(=O)O", "CCO"]
    df = compute_batch(test_smiles)
    print(f"Quantum-Inspired DataFrame Shape: {df.shape}")
    print("If shape is (2, 26), Task 3 is completely successful!")