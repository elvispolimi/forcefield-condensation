import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw_data')
SMI_DIR = os.path.join(DATA_DIR, 'smiles')
MOL2_DIR = os.path.join(DATA_DIR, 'mol2')
RAW_CSV_DIR = os.path.join(DATA_DIR, 'raw_csv')
INTEGRATED_DIR = os.path.join(DATA_DIR, 'integrated')
FINAL_CONDENSATION_TABLE_PATH = os.path.join(DATA_DIR, 'final_condensation_table')

HDF5_FILE_PATH = os.path.join(RAW_DATA_DIR, 'SPICE-1.1.2.hdf5')
HDF5_SUBSET_LIST = ['SPICE PubChem', 'SPICE DES Monomers', 'SPICE Dipeptides']
MULTIPROCESSING_CPU_COUNT = max(1, os.cpu_count() - 10)