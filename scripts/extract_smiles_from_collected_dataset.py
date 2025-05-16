import glob
import json
import os

import h5py
import numpy as np

from config import HDF5_SUBSET_LIST, HDF5_FILE_PATH, SMI_DIR, RAW_DATA_DIR


def read_h5py(file_path, output_folder):
    smiles_list = []
    with h5py.File(file_path, 'r') as f:
        for group_name in f.keys():
            group = f[group_name]
            subset = group['subset'][()]
            if isinstance(subset, (list, np.ndarray)):
                subset = tuple(subset)
            elif isinstance(subset, bytes):
                subset = subset.decode()

            subset_str = str(subset)
            if any(keyword in subset_str for keyword in HDF5_SUBSET_LIST):
                smiles = group['smiles'][()]
                smiles = smiles[0].decode()
                smiles_list.append(smiles)

    # Delete the repeated smiles
    smiles_list = list(set(smiles_list))

    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, 'hdf5.smi')
    with open(output_path, 'w') as f_out:
        for smiles in smiles_list:
            f_out.write(f"{smiles}\n")

    print(f"Extracted {len(smiles_list)} smiles into {output_path}")

def _recursive_search(data, target_key):
    """Recursively search for all target_key in a data structure."""
    found = []
    if isinstance(data, dict):
        for key, value in data.items():
            if key == target_key:
                found.append(value)
            else:
                found.extend(_recursive_search(value, target_key))
    elif isinstance(data, list):
        for item in data:
            found.extend(_recursive_search(item, target_key))
    return found

def extract_smiles_any_structure(datapath, output_folder, target_key='canonical_isomeric_explicit_hydrogen_mapped_smiles'):
    """
    Recursively search for a target key in JSON files and extract the corresponding SMILES.

    Args:
        datapath (str): Directory containing json files.
        output_folder (str): Path to write the extracted smiles.
        target_key (str): The key name to search for (default is smiles key).
    """
    all_json = glob.glob(os.path.join(datapath, '**', '*.json'), recursive=True)

    smiles_list = []

    for json_file in all_json:
        with open(json_file, 'r') as f:
            all_data = json.load(f)
            smiles_list.extend(_recursive_search(all_data, target_key))

    smiles_list = sorted(set(smiles_list))

    os.makedirs(output_folder, exist_ok=True)
    output_path = os.path.join(output_folder, 'json.smi')

    if len(smiles_list) > 0:
        # Write to file
        with open(output_path, 'w') as f_out:
            for smiles in smiles_list:
                f_out.write(f"{smiles}\n")

        print(f"Extracted {len(smiles_list)} smiles into {output_path}")

def main():
    if HDF5_FILE_PATH is not None and os.path.exists(HDF5_FILE_PATH):
        # Read the HDF5 file and extract smiles
        read_h5py(HDF5_FILE_PATH, SMI_DIR)
    else:
        print(f"HDF5 file not found: {HDF5_FILE_PATH}")

    extract_smiles_any_structure(RAW_DATA_DIR, SMI_DIR)

if __name__ == '__main__':
    main()
