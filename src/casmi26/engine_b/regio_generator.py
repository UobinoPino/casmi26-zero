import itertools
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors, AllChem

def get_ordered_ring(mol, ring_indices):
    """Orders ring atoms sequentially along the perimeter."""
    ordered = [ring_indices[0]]
    curr = ring_indices[0]
    visited = {curr}
    ring_set = set(ring_indices)
    while len(ordered) < len(ring_indices):
        atom = mol.GetAtomWithIdx(curr)
        found = False
        for nbr in atom.GetNeighbors():
            n_idx = nbr.GetIdx()
            if n_idx in ring_set and n_idx not in visited:
                ordered.append(n_idx)
                visited.add(n_idx)
                curr = n_idx
                found = True
                break
        if not found:
            break
    return ordered if len(ordered) == len(ring_indices) else list(ring_indices)

def generate_constitutional_isomers(smi, max_variants=35):
    """
    Given a parent SMILES string:
    Generates:
    1. Aromatic 6-ring regioisomers (ortho/meta/para migrations and swaps)
    2. Heteroaromatic N-position permutations in pyridine / pyrimidine / pyrazine rings
    3. Methoxy / Phenol swap (Ar-OMe + Ar-H <-> Ar-OH + Ar-Me)
    4. N-alkyl to Ar-alkyl shifts (Tertiary N-Me -> Secondary NH + Ar-Me)
    5. Carbonyl / Enol ring unsaturation shifts
    Guarantees exact elemental formula conservation and distinct InChIKey14.
    """
    mol = Chem.MolFromSmiles(smi)
    if not mol:
        return []
    
    parent_key = Chem.MolToInchiKey(mol)[:14]
    parent_formula = rdMolDescriptors.CalcMolFormula(mol)
    
    generated = {} # InChIKey14 -> SMILES

    def try_add_mol(m):
        if not m: return
        try:
            Chem.SanitizeMol(m)
            k = Chem.MolToInchiKey(m)[:14]
            if k != parent_key and k not in generated:
                if rdMolDescriptors.CalcMolFormula(m) == parent_formula:
                    generated[k] = Chem.MolToSmiles(m)
        except Exception:
            pass

    # -------------------------------------------------------------
    # 1. Aromatic 6-ring Regioisomers & Heteroaromatic Permutations
    # -------------------------------------------------------------
    ring_info = mol.GetRingInfo()
    aromatic_6rings = [r for r in ring_info.AtomRings() 
                       if len(r) == 6 and all(mol.GetAtomWithIdx(i).GetIsAromatic() for i in r)]
    
    for ring in aromatic_6rings:
        ordered_ring = get_ordered_ring(mol, ring)
        if len(ordered_ring) != 6:
            continue
        ring_set = set(ordered_ring)
        
        # Identify ring substituents
        subs = []
        for pos, r_idx in enumerate(ordered_ring):
            atom = mol.GetAtomWithIdx(r_idx)
            for nbr in atom.GetNeighbors():
                if nbr.GetIdx() not in ring_set:
                    subs.append((pos, r_idx, nbr.GetIdx()))
        
        pos_map = {r_idx: pos for pos, r_idx in enumerate(ordered_ring)}
        ring_atom_at_pos = {pos: r_idx for pos, r_idx in enumerate(ordered_ring)}
        occupied = {pos for pos, _, _ in subs}
        free_c = [
            p for p in range(6) 
            if p not in occupied and mol.GetAtomWithIdx(ring_atom_at_pos[p]).GetAtomicNum() == 6
        ]
        
        # 1a. Single substituent migrations
        for _, sub_ring_idx, ext_idx in subs:
            for target_pos in free_c:
                target_atom = ring_atom_at_pos[target_pos]
                try:
                    em = Chem.EditableMol(mol)
                    em.RemoveBond(sub_ring_idx, ext_idx)
                    em.AddBond(target_atom, ext_idx, Chem.BondType.SINGLE)
                    try_add_mol(em.GetMol())
                except Exception:
                    continue
        
        # 1b. Pairwise substituent swaps
        if len(subs) >= 2:
            for (p1, r1, ext1), (p2, r2, ext2) in itertools.combinations(subs, 2):
                if mol.GetAtomWithIdx(ext1).GetAtomicNum() != mol.GetAtomWithIdx(ext2).GetAtomicNum():
                    try:
                        em = Chem.EditableMol(mol)
                        em.RemoveBond(r1, ext1)
                        em.RemoveBond(r2, ext2)
                        em.AddBond(r1, ext2, Chem.BondType.SINGLE)
                        em.AddBond(r2, ext1, Chem.BondType.SINGLE)
                        try_add_mol(em.GetMol())
                    except Exception:
                        continue

        # 1c. Heteroaromatic N-position permutation (e.g. Pyridine / Pyrazine)
        atom_symbols = [mol.GetAtomWithIdx(i).GetSymbol() for i in ordered_ring]
        if 'N' in atom_symbols and len(subs) >= 1:
            c_positions = [pos for pos, r_idx in enumerate(ordered_ring) if mol.GetAtomWithIdx(r_idx).GetSymbol() == 'C']
            if len(c_positions) >= len(subs):
                # Try all relative position permutations on aromatic ring
                for new_positions in itertools.permutations(c_positions, len(subs)):
                    if list(new_positions) == [s[0] for s in subs]:
                        continue
                    try:
                        em = Chem.EditableMol(mol)
                        for _, old_r_idx, ext_idx in subs:
                            em.RemoveBond(old_r_idx, ext_idx)
                        for new_pos, (_, _, ext_idx) in zip(new_positions, subs):
                            new_r_idx = ordered_ring[new_pos]
                            em.AddBond(new_r_idx, ext_idx, Chem.BondType.SINGLE)
                        m_new = em.GetMol()
                        try_add_mol(m_new)
                    except Exception:
                        continue

    # -------------------------------------------------------------
    # 2. Methoxy / Phenol Exchange (Ar-OMe + Ar-H <-> Ar-OH + Ar-Me)
    # -------------------------------------------------------------
    try:
        rxn_swap1 = AllChem.ReactionFromSmarts('[c:1]-[O:2]-[CH3:3].[c;H1:4] >> [c:1]-[O:2][H].[c:4]-[CH3:3]')
        ps1 = rxn_swap1.RunReactants((mol, mol))
        for p in ps1:
            # Check intramolecular product
            try_add_mol(p[0])
    except Exception:
        pass

    # Direct intramolecular Ar-OMe -> Ar-OH + Ar-Me SMARTS
    try:
        ar_ome = mol.GetSubstructMatches(Chem.MolFromSmarts('[c:1]-[O:2]-[CH3:3]'))
        ar_ch = mol.GetSubstructMatches(Chem.MolFromSmarts('[c;H1:4]'))
        if ar_ome and ar_ch:
            for c_ar, o_idx, me_idx in ar_ome:
                for (target_c,) in ar_ch:
                    if target_c != c_ar and target_c != o_idx:
                        try:
                            em = Chem.EditableMol(mol)
                            em.RemoveBond(o_idx, me_idx)
                            em.AddBond(target_c, me_idx, Chem.BondType.SINGLE)
                            try_add_mol(em.GetMol())
                        except Exception:
                            continue
    except Exception:
        pass

    # -------------------------------------------------------------
    # 3. N-Alkyl to Ar-Alkyl Shift (Tertiary N-Me -> Secondary NH + Ar-Me)
    # -------------------------------------------------------------
    n_me_matches = mol.GetSubstructMatches(Chem.MolFromSmarts('[#7;X3:1]-[CH3:2]'))
    ar_ch_matches = mol.GetSubstructMatches(Chem.MolFromSmarts('[c;H1:1]'))
    
    if n_me_matches and ar_ch_matches:
        for n_idx, me_idx in n_me_matches:
            for (c_ar,) in ar_ch_matches:
                try:
                    em = Chem.EditableMol(mol)
                    em.RemoveBond(n_idx, me_idx)
                    em.AddBond(c_ar, me_idx, Chem.BondType.SINGLE)
                    try_add_mol(em.GetMol())
                except Exception:
                    continue

    # -------------------------------------------------------------
    # 4. Carbonyl / Enol Ring Unsaturation Shifts
    # -------------------------------------------------------------
    try:
        rxn_en = AllChem.ReactionFromSmarts('[C:1](=[O:4])[C;H1,H2:2][C;H1,H2:3] >> [C:1](-[O:4][H])[C:2]=[C:3]')
        ps = rxn_en.RunReactants((mol,))
        for p in ps:
            try_add_mol(p[0])
    except Exception:
        pass

    return list(generated.values())[:max_variants]

if __name__ == '__main__':
    test_smiles = [
        'COc1ccc(N2CC(C(=O)Nc3nncn3C3CC3)CC2=O)cc1',
        'CN(Cc1ncccc1C(=O)O)CC1(c2ccc(Br)cc2)CC1',
        'COc1ccnc(CN2CCOCC3(CCCC3)C2)c1OC'
    ]
    for s in test_smiles:
        variants = generate_constitutional_isomers(s)
        print(f'Parent: {s}')
        print(f'  Generated {len(variants)} constitutional isomers:')
        for v in variants[:6]:
            print(f'   -> {v}')
