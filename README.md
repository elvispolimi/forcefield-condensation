# forcefield-condensation
Here is the code repository and resources for the paper "Condensation of Forcefield Parameters from Massively Predicted Statistical Distributions".
By following the steps below, you can generate the condensation table from the dataset you collected.
If you prefer to directly use the condensation table reported in the paper, it is available for download in the `Final_Condensation_Table_Example` folder.

---

## Condensation Table Generation Workflow
![CondensationTableGenerationProcess.png](./docs/images/CondensationTableGenerationProcess.png)

---

## Installation
### Clone the repository
```bash
git clone git@github.com:ZHANG-Y-D/forcefield-condensation.git
cd forcefield-condensation
```

### Pull and Run the Docker Image
```bash
# Pull the latest Docker image
sudo docker pull yuedongzhang/forcefield-condensation:latest

# Create cache directory if it doesn't exist
mkdir -p ~/.cache

# Run the Docker container
sudo docker run --rm -it \
  -u $(id -u):$(id -g) \
  -v $(pwd):/workspace \
  -v $HOME/.cache:/home/mambauser/.cache \
  -e HOME=/home/mambauser \
  -w /workspace \
  yuedongzhang/forcefield-condensation:latest
```

### Inside the Docker Container
```bash
# Activate the micromamba environment
micromamba activate forcefield_condensation

# (Optional) Export PYTHONPATH
export PYTHONPATH=$(pwd)
```

---

## Condensation Table Generation: Step-by-Step
### Step 1: Dataset Collection
The datasets used in this work are publicly available at:

* [https://github.com/openforcefield/qca-dataset-submission/](https://github.com/openforcefield/qca-dataset-submission/)
* [https://github.com/openmm/spice-dataset/releases](https://github.com/openmm/spice-dataset/releases)

Download your datasets and place them in the appropriate subfolders under the `data/` directory:

* For `.hdf5` or `.json`: use `data/raw_data/`
* For `.smi` (SMILES files): use `data/smiles/` if you downloaded the SMILES files directly.

---

### Step 2: Configuration
Edit the `config.py` file to reflect your dataset setup. Example:
```python
HDF5_FILE_PATH = os.path.join(RAW_DATA_DIR, 'SPICE-1.1.2.hdf5')
HDF5_SUBSET_LIST = ['SPICE PubChem', 'SPICE DES Monomers', 'SPICE Dipeptides']
MULTIPROCESSING_CPU_COUNT = max(1, os.cpu_count() - 10)
```

The default values are configured to suit most cases. 
However, it is recommended to verify again all fields to ensure that the paths and subset lists are correctly specified.

---

### Step 3: Run the Scripts
Once the dataset has been collected, you have two options for proceeding:

1. Execute the entire workflow using the `main.py` script, or
2. Run the component scripts sequentially for step-by-step processing.

To run the complete pipeline via `main.py`:

```bash
# Execute the main script to initiate the full processing pipeline
python main.py
```

After the script execution you will find the final condensation table in `data/final_condensation_table`.
Moreover, if you need to perform the computation manually, the sections below highlight each step.

---

#### Step 3a: SMILES Extraction
If your dataset is not already in SMILES format, extract SMILES strings with:
```bash
# Extract the smiles from the dataset
python scripts/extract_smiles_from_collected_dataset.py
```
> *Skip this step if you have already downloaded or obtained the `.smi` files.*

---

#### Step 3b: Generate MOL2 Files and Assign Atom Types
Generate molecular conformations in `MOL2` format from the `SMILES`, this process also assigns `MMFF94/Sybyl` atom types to the molecules.

```bash
# Generate mol2 files from smi
python scripts/generate_mol2_from_smi.py
```

---

#### Step 3c: Generate Condensation Table
```bash
# Generate the condensation table
python scripts/condensation_table_generation_workflow.py
```
This process includes the following steps:

1. **Espaloma inference**: Apply Espaloma to infer force field parameters for the molecules.
2. **Parameter integration**: Integrate all predicted parameters into a single csv file.
3. **Condensation table creation**: Generated the final table by `groupby` the same atom types from the integrated table.

During the `groupby` operation, we treated the following atom orders as equivalent:
* **Bond**: `1-2` ≡ `2-1`
* **Angle**: `1-2-3` ≡ `3-2-1`
* **Proper torsion**: `1-2-3-4` ≡ `4-3-2-1`
* **Improper torsion**: All permutations where the central atom remains in the second position (e.g., `1-2-3-4`, `1-2-4-3`, `3-2-1-4`, `3-2-4-1`, `4-2-1-3`, `4-2-3-1`). The order of the three peripheral atoms does not affect equivalence.

All intermediate results are saved in separate folders to enhance transparency and facilitate verification.

---

## ⚠️ Compatibility Warning
This repository was developed and tested on an **x86\_64 architecture** machine running:

* **OS**: Ubuntu 24.04.2 LTS (`x86_64`, kernel `6.8.0-52-generic`)
* **CPU**: AMD EPYC 7282

The provided Docker image (`yuedongzhang/forcefield-condensation`) includes dependencies such as **PyTorch**, which may **fail to install or run** correctly on systems using **Apple Silicon** or other ARM64-based architectures.

Furthermore, to improve portability and compatibility for users without CUDA, we have explicitly installed the **CPU-only version** of Tensorflow:

```
tensorflow-cpu==2.15.0
```

