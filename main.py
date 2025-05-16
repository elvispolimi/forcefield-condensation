import os

from config import HDF5_FILE_PATH, SMI_DIR, RAW_DATA_DIR, MOL2_DIR, RAW_CSV_DIR, INTEGRATED_DIR, \
    FINAL_CONDENSATION_TABLE_PATH
from scripts.condensation_table_generation_workflow import inference_and_save_parameters, integrate_all_csv, \
    generate_final_condensation_table
from scripts.extract_smiles_from_collected_dataset import read_h5py, extract_smiles_any_structure
from scripts.generate_mol2_from_smi import from_smiles_to_mol2


def main():
    if HDF5_FILE_PATH is not None and os.path.exists(HDF5_FILE_PATH):
        # Read the HDF5 file and extract smiles
        read_h5py(HDF5_FILE_PATH, SMI_DIR)
    else:
        print(f"HDF5 file not found: {HDF5_FILE_PATH}")

    extract_smiles_any_structure(RAW_DATA_DIR, SMI_DIR)

    from_smiles_to_mol2(SMI_DIR, MOL2_DIR)

    inference_and_save_parameters(MOL2_DIR, RAW_CSV_DIR)
    integrate_all_csv(RAW_CSV_DIR, INTEGRATED_DIR)
    generate_final_condensation_table(INTEGRATED_DIR, FINAL_CONDENSATION_TABLE_PATH)

if __name__ == "__main__":
    main()