import glob
import os

from openbabel import openbabel as ob
from openbabel import pybel
import hashlib
from functools import partial
from multiprocessing import Pool

from config import SMI_DIR, MOL2_DIR, MULTIPROCESSING_CPU_COUNT


def generate_mol2_with_atom_types(smiles_string, output_path):
    try:
        # 1. Read SMILES
        mol = pybel.readstring("smi", smiles_string)
        mol.title = smiles_string

        # 2. Add hydrogens
        mol.addh()

        # 3. Generate 3D coordinates
        # Conformation is not important here, set 500 if you want a good conformation
        mol.make3D(forcefield="mmff94", steps=10)

        # 4. Access the underlying OBMol object
        obmol = mol.OBMol

        num_atoms = obmol.NumAtoms()
        num_bonds = obmol.NumBonds()

        # 5. Perceive atom types (for Sybyl types)
        mol2_text = mol.write("mol2")

        sybyl_types = []
        in_atoms = False
        for line in mol2_text.splitlines():
            if line.startswith("@<TRIPOS>ATOM"):
                in_atoms = True
                continue
            if in_atoms:
                if line.startswith("@<TRIPOS>"):
                    break
                parts = line.split()
                sybyl_types.append(parts[5] if len(parts) > 5 else None)

        # 6. Generate MMFF94 atom types
        ff = ob.OBForceField.FindForceField("MMFF94")
        if not ff:
            raise RuntimeError("MMFF94 force field not found.")
        if not ff.Setup(obmol):
            raise RuntimeError(f"MMFF94 Setup failed for {smiles_string}")
        ff.GetAtomTypes(obmol)

        # 7. Add atom block
        atom_lines = []
        for idx, (atom, sybyl_type) in enumerate(zip(ob.OBMolAtomIter(obmol), sybyl_types), start=1):
            x, y, z = atom.GetX(), atom.GetY(), atom.GetZ()
            mmff_type_data = atom.GetData("FFAtomType")
            mmff_type = mmff_type_data.GetValue() if mmff_type_data else "UNK"

            element = atom.GetAtomicNum()  # element number
            symbol = ob.GetSymbol(element)

            comment = mmff_type

            line = f"{idx:>6} {symbol:<2} {x:10.4f} {y:10.4f} {z:10.4f} {sybyl_type:<6} 1 **** 0.0 # {comment}"
            atom_lines.append(line)

        bond_lines = []
        for idx, bond in enumerate(ob.OBMolBondIter(obmol), start=1):
            begin_idx = bond.GetBeginAtomIdx()
            end_idx = bond.GetEndAtomIdx()
            bond_order = bond.GetBondOrder()
            bond_lines.append(f"{idx:>6} {begin_idx:>4} {end_idx:>4} {bond_order}")

        mol2_content = ["@<TRIPOS>MOLECULE", f"{smiles_string}", f"\t{num_atoms}\t{num_bonds}\t1\t0\t0", "SMALL",
                        "GAST_HUCK", "# @<LIGEN>YAML", f"# smiles: {smiles_string}", "# force_field: mmff94",
                        "# rings:", "#   - no rings info", "", "@<TRIPOS>ATOM"]

        mol2_content.extend(atom_lines)
        mol2_content.append("@<TRIPOS>BOND")
        mol2_content.extend(bond_lines)
        mol2_content.append("@<TRIPOS>SUBSTRUCTURE")
        mol2_content.append("     1 UNKNOWN        1")

        mol2_name = hashlib.sha256(smiles_string.encode()).hexdigest()[:12]
        output_file = os.path.join(output_path, f'{str(mol2_name)}.mol2')
        with open(output_file, 'w') as f_out:
            f_out.write('\n'.join(mol2_content))

    except Exception as e:
        print(f"Error processing SMILES '{smiles_string}': {e}")

def from_smiles_to_mol2(data_path: str, output_path: str) -> None:

    os.makedirs(output_path, exist_ok=True)
    all_smiles_path = glob.glob(os.path.join(data_path, "*.smi"))

    all_smiles = []
    for smi_path in all_smiles_path:
        with open(smi_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                smiles = line.strip()
                all_smiles.append(smiles)

    all_smiles = list(set(all_smiles))

    os.makedirs(output_path, exist_ok=True)
    with Pool(processes=MULTIPROCESSING_CPU_COUNT) as pool:
        pool.map(partial(generate_mol2_with_atom_types, output_path=output_path), all_smiles)

def main():
    from_smiles_to_mol2(SMI_DIR, MOL2_DIR)

if __name__ == '__main__':
    main()
