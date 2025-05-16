import glob
import os
import re
from decimal import Decimal
from functools import partial
from multiprocessing import Pool
from typing import List, Tuple, Callable, Union, Optional

import dask.dataframe as dd
import espaloma as esp
import numpy as np
import pandas as pd
import torch
from openff.toolkit.topology import Molecule
from rdkit.Chem import rdmolfiles

from config import MULTIPROCESSING_CPU_COUNT, MOL2_DIR, RAW_CSV_DIR, INTEGRATED_DIR, FINAL_CONDENSATION_TABLE_PATH


def _process_torsion_dataframe(
        df_torsion_input: pd.DataFrame,
        atom_type_name_col: str,
        canonical_func: Callable[[str], str],
        periodicities_range: range,
) -> pd.DataFrame:
    """
    Processes a torsion DataFrame to compute median k and phase values for each atom type.

    Args:
        df_torsion_input: Input DataFrame containing torsion parameters.
        atom_type_name_col: Name of the column containing atom type identifiers.
        canonical_func: Function to canonicalize atom type names.
        periodicities_range: Range of periodicities to consider (e.g., range(1, 7)).

    Returns:
        A DataFrame with median k and phase values for each torsion type and periodicity.
    """
    df_torsion = df_torsion_input.copy()
    df_torsion[atom_type_name_col] = df_torsion[atom_type_name_col].apply(canonical_func)

    results_list = []
    # Group by the canonical atom type name
    grouped_torsion = df_torsion.groupby(atom_type_name_col)

    for group_name, group_data in grouped_torsion:
        torsion_result_row = {atom_type_name_col: group_name}
        for periodicity in periodicities_range:
            k_median, phase_median = compute_median_torsion_k_and_phase(
                group_data, periodicity
            )
            torsion_result_row[f"k_t_{periodicity}_median"] = k_median
            torsion_result_row[f"phase_t_{periodicity}_median"] = phase_median
        results_list.append(torsion_result_row)
    return pd.DataFrame(results_list)

def compute_median_torsion_k_and_phase(df_group_data: pd.DataFrame, periodicity: int)-> Tuple[float, float]:
    """
    Computes the median k and phase for a group of torsions with a specific periodicity.
    The method involves inverting k values where phase is non-zero before median calculation,
    then determining final k (always positive) and phase (0 or pi).

    Args:
        df_group_data: DataFrame for a specific torsion type group.
        periodicity: The periodicity term (e.g., 1, 2, ..., 6).

    Returns:
        A tuple containing the median k (force constant) and median phase.
    """

    k_col = "k_t_" + str(periodicity) + "_processed"
    phase_col = "k_t_" + str(periodicity) + "_phase_processed"

    data_copy = df_group_data.copy()

    # Step 1: Multiply k_t_processed by -1 if corresponding phase is non-zero
    # Inverting k_t_processed values where phase is non-zero
    data_copy.loc[data_copy[phase_col] != 0, k_col] *= -1

    # Step 2: Compute the median of k_t_processed values
    median_value = np.median(data_copy[k_col])

    # Step 3: Determine the absolute value of the median for k and phase based on sign
    k_median = abs(median_value)  # Always positive k_median

    if median_value < 0:
        phase_median = np.pi  # Set phase_median to pi if k was negative
    else:
        phase_median = 0  # Set phase_median to 0 if k was positive or zero

    return k_median, phase_median

def _process_generic_params(
    df_input: pd.DataFrame,
    atom_type_name_col: str,
    canonical_func: Optional[Callable[[str], str]],
    value_cols: List[str],
) -> pd.DataFrame:
    """
    Helper function to process generic parameters (bond, angle, nonbonded)
    by applying a canonicalization function and computing medians.

    Args:
        df_input: Input DataFrame.
        atom_type_name_col: Name of the atom type column.
        canonical_func: Function to canonicalize atom type names.
        value_cols: List of column names for which to compute medians.

    Returns:
        Processed DataFrame with median values.
    """
    df_copy = df_input.copy()
    if canonical_func is not None:
        df_copy[atom_type_name_col] = df_copy[atom_type_name_col].apply(canonical_func)

    return (
        df_copy[[atom_type_name_col] + value_cols]
        .groupby(atom_type_name_col)
        .median()
        .reset_index()
    )

def generate_final_condensation_table(
    integrated_csv_path: str,
    final_table_path: str
) -> None:
    """
    Generates and saves final condensed parameter tables for bonds, angles,
    proper torsions, improper torsions, and nonbonded interactions.

    Parameters are grouped by atom types (Sybyl and MMFF94), canonicalized,
    and median values are computed.

    Args:
        integrated_csv_path: Directory path containing the integrated CSV files.
        final_table_path: Directory path to save the final CSV files.
    """
    os.makedirs(final_table_path, exist_ok=True)

    df_bond = pd.read_csv(os.path.join(integrated_csv_path, "bond.csv"))
    df_angle = pd.read_csv(os.path.join(integrated_csv_path, "angle.csv"))
    df_proper_torsion = pd.read_csv(os.path.join(integrated_csv_path, "proper_torsion.csv"))
    df_improper_torsion = pd.read_csv(os.path.join(integrated_csv_path, "improper_torsion.csv"))
    df_nonbonded = pd.read_csv(os.path.join(integrated_csv_path, "nonbonded.csv"))

    ATOM_TYPE_COLUMNS = ["Sybyl_Atom_Type", "MMFF94_Atom_Type"]
    PROPER_TORSION_PERIODICITIES = range(1, 7)
    IMPROPER_TORSION_PERIODICITIES = range(1, 3)

    for atom_type_name in ATOM_TYPE_COLUMNS:
        df_bond_final = _process_generic_params(
            df_bond, atom_type_name, canonical_atom_type_func,
            ["reference_bond_length_processed", "k_r_processed"]
        )

        df_angle_final = _process_generic_params(
            df_angle, atom_type_name, canonical_atom_type_func,
            ["reference_angle_processed", "k_a_processed"]
        )

        df_proper_torsion_final = _process_torsion_dataframe(
            df_proper_torsion,
            atom_type_name,
            canonical_atom_type_func,
            PROPER_TORSION_PERIODICITIES,
        )

        df_improper_torsion_final = _process_torsion_dataframe(
            df_improper_torsion,
            atom_type_name,
            canonical_atom_type_improper_torsion_func,
            IMPROPER_TORSION_PERIODICITIES,
        )

        df_nonbonded_final = _process_generic_params(
            df_nonbonded, atom_type_name, None,
            ["charge_processed", "sigma_processed", "epsilon_processed"]
        )

        # Save the dataframes using Pandas
        df_bond_final.to_csv(os.path.join(final_table_path, f"final_bond_{atom_type_name}.csv"), index=False)
        df_angle_final.to_csv(os.path.join(final_table_path, f"final_angle_{atom_type_name}.csv"), index=False)
        df_proper_torsion_final.to_csv(os.path.join(final_table_path, f"final_proper_torsion_{atom_type_name}.csv"), index=False)
        df_improper_torsion_final.to_csv(os.path.join(final_table_path, f"final_improper_torsion_{atom_type_name}.csv"), index=False)
        df_nonbonded_final.to_csv(os.path.join(final_table_path, f"final_nonbonded_{atom_type_name}.csv"), index=False)

def extract_torsion_values(s: Union[str, int, float]) -> Tuple[Union[Decimal, float, None], Union[float, None]]:
    """
    Extracts k (force constant) and phase values from a string representation.

    The string format is expected to be like:
    'Quantity(value=xxx, unit=kilojoule/mole), Quantity(value=yyy, unit=radian)'

    Args:
        s: Input string or numeric zero.

    Returns:
        A tuple (k_value, phase_value).
        or (None, None) if parsing fails.
    """
    if isinstance(s, (int, float)) and s == 0:
        return Decimal('0.0000'), 0.0
    if isinstance(s, str) and s.strip() == '0':
        return Decimal('0.0000'), 0.0
    pattern = r'Quantity\(value=([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?), unit=kilojoule\/mole\), Quantity\(value=([\d\.]+), unit=radian\)'
    match = re.search(pattern, s)
    if match:
        k_t_1 = Decimal(match.group(1)).quantize(Decimal('0.0001'))
        phase = float(match.group(2))
        # print(f"Extracted values: {k_t_1}, {phase}")
        return k_t_1, phase
    else:
        print(f"Could not parse value: {s}")
        return None, None

def canonical_atom_type_func(atom_type_name: str) -> str:
    """
    Canonicalizes a hyphen-separated atom type name by sorting its components.
    E.g., "C-O" becomes "C-O", "O-C" also becomes "C-O".
    Handles di-atomic, tri-atomic, and tetra-atomic types.

    Args:
        atom_type_name: The atom type name string (e.g., "C1-N2").

    Returns:
        The canonicalized atom type name.
    """
    atom_type_name = str(atom_type_name)
    atoms = atom_type_name.split('-')
    if len(atoms) < 2:  # Should not happen for valid types
        return atom_type_name
    return '-'.join(min([atoms, atoms[::-1]]))


def canonical_atom_type_improper_torsion_func(atom_type_name: str) -> str:
    """
    Canonicalizes an improper torsion atom type name (e.g., "C1-C2-C3-H1").
    The central atom (second atom) is fixed, and the other three atoms (1st, 3rd, 4th)
    are sorted alphabetically.

    Example: Input C-N-O-H with N as central.
             Output: C-N-H-O

    Args:
        atom_type_name: The improper torsion atom type name (e.g., "C-CA-N-H").

    Returns:
        The canonicalized improper torsion atom type name.
    """
    atom_type_name = str(atom_type_name)
    atoms = atom_type_name.split('-')
    first_third_fourth = [atoms[0], atoms[2], atoms[3]]
    first_third_fourth = sorted(first_third_fourth)
    return f"{first_third_fourth[0]}-{atoms[1]}-{first_third_fourth[1]}-{first_third_fourth[2]}"


def process_column_for_unit(df: pd.DataFrame, column: str, unit: str, precision: str) -> pd.Series:
    """
    Processes a DataFrame column containing string values with units (e.g., "1.23 nm")
    to extract numeric values, convert them to a specific precision using Decimal,
    and then return as float.

    Args:
        df: The input DataFrame.
        column: The name of the column to process.
        unit: The unit string to be removed (e.g., "nm", "kJ/(nm**2 mol)").
        precision: The precision string for Decimal quantization (e.g., '0.0001').

    Returns:
        A pandas Series containing the processed numeric values as floats.
    """
    # Regex to find floating point numbers, including scientific notation
    pattern = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')

    def process_value(x):
        try:
            value_str = pattern.search(x.replace(unit, "").strip())
            if value_str:
                value = float(value_str.group())
                return Decimal(value).quantize(Decimal(precision))
            else:
                raise ValueError(f"Could not parse value: {x}")
        except Exception as e:
            print(f"Error processing value {x} in column {column}: {e}")
            raise ValueError(f"Could not parse value: {x}")

    return df[column].apply(process_value).astype(float)


def integrate_all_csv(csv_path: str, integrated_csv_path: str) -> None:
    """
    Integrates multiple sets of CSV files (bond, angle, torsion, nonbonded)
    from different paths into a single set of processed CSV files.

    Args:
        csv_path: Directory containing raw predicted csv paramters.
        integrated_csv_path: Directory path to save the integrated and processed parameters.
    """

    all_eb = []
    all_ea = []
    all_et = []
    all_enb = []

    all_eb.extend(glob.glob(os.path.join(csv_path, 'bond_*.csv')))
    all_ea.extend(glob.glob(os.path.join(csv_path, 'angle_*.csv')))
    all_et.extend(glob.glob(os.path.join(csv_path, 'torsion_*.csv')))
    all_enb.extend(glob.glob(os.path.join(csv_path, 'nonbonded_*.csv')))

    # they should have the same length
    assert len(all_eb) == len(all_ea) == len(all_et) == len(all_enb)

    df_eb = dd.read_csv(all_eb).compute()
    df_ea = dd.read_csv(all_ea).compute()
    df_et = dd.read_csv(all_et).compute()
    df_enb = dd.read_csv(all_enb).compute()

    reference_bond_length_processed = process_column_for_unit(df_eb, "reference_bond_length", "nm", '0.0001')
    k_r_processed = process_column_for_unit(df_eb, "k_r", "kJ/(nm**2 mol)", '0.0001')
    reference_angle_processed = process_column_for_unit(df_ea, "reference_angle", "rad", '0.0001')
    k_a_processed = process_column_for_unit(df_ea, "k_a", "kJ/(mol rad**2)", '0.0001')
    charge_processed = process_column_for_unit(df_enb, "charge", "e", '0.0001')
    sigma_processed = process_column_for_unit(df_enb, "sigma", "nm", '0.0001')
    epsilon_processed = process_column_for_unit(df_enb, "epsilon", "kJ/mol", '0.0001')

    df_eb = df_eb.copy()
    df_eb['reference_bond_length_processed'], df_eb['k_r_processed'] = reference_bond_length_processed, k_r_processed

    df_ea = df_ea.copy()
    df_ea['reference_angle_processed'], df_ea['k_a_processed'] = reference_angle_processed, k_a_processed
    df_enb['charge_processed'], df_enb['sigma_processed'], df_enb['epsilon_processed'] = charge_processed, sigma_processed, epsilon_processed

    df_et = df_et.copy()
    for i in range(1, 7):
        df_et[[f'k_t_{i}_processed', f'k_t_{i}_phase_processed']] = df_et[f'k_t_{i}'].apply(lambda x: pd.Series(extract_torsion_values(x)))

    # Check for improper torsion: when k_t_3 to k_t_6 are all zeros
    df_et['torsion_type'] = df_et.apply(
        lambda row: 'improper torsion' if ((row['k_t_3'] == 0 and row['k_t_4'] == 0 and row['k_t_5'] == 0 and row['k_t_6'] == 0) or
                                           (row['k_t_3'] == '0' and row['k_t_4'] == '0' and row['k_t_5'] == '0' and row['k_t_6'] == '0'))
        else 'proper torsion', axis=1
    )

    # Separate proper and improper torsions
    df_proper_torsion = df_et[df_et['torsion_type'] == 'proper torsion'].copy()
    df_improper_torsion = df_et[df_et['torsion_type'] == 'improper torsion'].copy()

    os.makedirs(integrated_csv_path, exist_ok=True)
    # Save the dataframes using Pandas
    df_eb.to_csv(os.path.join(integrated_csv_path, "bond.csv"), index=False)
    df_ea.to_csv(os.path.join(integrated_csv_path, "angle.csv"), index=False)
    df_proper_torsion.to_csv(os.path.join(integrated_csv_path, "proper_torsion.csv"), index=False)
    df_improper_torsion.to_csv(os.path.join(integrated_csv_path, "improper_torsion.csv"), index=False)
    df_enb.to_csv(os.path.join(integrated_csv_path, "nonbonded.csv"), index=False)


def predict_save_parameters(dataset_mol2_file: str, csv_path: str) -> None:
    """
    Predicts parameters for a single molecule using Espaloma,
    extracts them, and saves them to CSV files.

    Args:
        dataset_mol2_file: Path to the input MOL2 file.
        csv_path: Directory path to save the output CSV files.
    """
    molecule_name = os.path.basename(dataset_mol2_file).split(".")[0]
    eb_path = os.path.join(csv_path, f'bond_{molecule_name}.csv')
    ea_path = os.path.join(csv_path, f'angle_{molecule_name}.csv')
    et_path = os.path.join(csv_path, f'torsion_{molecule_name}.csv')
    enb_path = os.path.join(csv_path, f'nonbonded_{molecule_name}.csv')

    # If all the csv files exist, skip the inference
    if os.path.exists(eb_path) and os.path.exists(ea_path) and os.path.exists(et_path) and os.path.exists(enb_path):
        return

    df_eb = pd.DataFrame(columns=["Atom_Index", "Sybyl_Atom_Type", "MMFF94_Atom_Type", "reference_bond_length", "k_r"])
    df_ea = pd.DataFrame(columns=["Atom_Index", "Sybyl_Atom_Type", "MMFF94_Atom_Type", "reference_angle", "k_a"])
    df_et = pd.DataFrame(columns=["Atom_Index", "Sybyl_Atom_Type", "MMFF94_Atom_Type", "k_t_1", "k_t_2", "k_t_3", "k_t_4", "k_t_5", "k_t_6"])
    df_enb = pd.DataFrame(columns=["Atom_Index", "Sybyl_Atom_Type", "MMFF94_Atom_Type", "charge", "sigma", "epsilon"])

    try:
        print(f"Processing {dataset_mol2_file}")
        sybyl_atom_types = []
        mmff_atom_types = []
        with open(dataset_mol2_file, "r") as f:
            mol2_content = f.read()
            lines = mol2_content.splitlines()
            atom_section = False
            for line in lines:
                if line.startswith("@<TRIPOS>ATOM"):
                    atom_section = True
                    continue
                if atom_section and line.startswith("@<TRIPOS>"):
                    atom_section = False
                if atom_section:
                    parts = line.split()
                    if len(parts) > 10:
                        sybyl_atom_types.append(parts[5])
                        mmff_atom_types.append(parts[10])
                        # print(f"Atom {parts[1]}: Sybyl {parts[5]}, MMFF94 {parts[10]}")
                    else:
                        print(f"Error parsing atom line: {parts}")


        main_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        espaloma_model = esp.get_model("latest")
        espaloma_model = espaloma_model.eval()
        espaloma_model = espaloma_model.to(main_device)

        rdkit_mol = rdmolfiles.MolFromMol2Block(mol2_content, sanitize=True, removeHs=False)
        molecule = Molecule.from_rdkit(rdkit_mol)
        molecule_graph = esp.Graph(molecule)
        molecule_graph.heterograph = molecule_graph.heterograph.to(main_device)
        espaloma_model(molecule_graph.heterograph)
        molecule_graph.heterograph = molecule_graph.heterograph.to("cpu")
        openmm_system = esp.graphs.deploy.openmm_system_from_graph(molecule_graph)

        for force in openmm_system.getForces():
            force_type = type(force).__name__
            if force_type == 'HarmonicBondForce':
                for i in range(force.getNumBonds()):
                    p1, p2, length, k = force.getBondParameters(i)

                    df_eb.loc[len(df_eb)] = {"Atom_Index": f"{p1}-{p2}",
                                             "Sybyl_Atom_Type": f"{sybyl_atom_types[p1]}-{sybyl_atom_types[p2]}",
                                             "MMFF94_Atom_Type": f"{mmff_atom_types[p1]}-{mmff_atom_types[p2]}",
                                             "reference_bond_length": length,
                                             "k_r": k}

            elif force_type == 'HarmonicAngleForce':
                for i in range(force.getNumAngles()):
                    p1, p2, p3, ref_angle, k = force.getAngleParameters(i)

                    df_ea.loc[len(df_ea)] = {"Atom_Index": f"{p1}-{p2}-{p3}",
                                             "Sybyl_Atom_Type": f"{sybyl_atom_types[p1]}-{sybyl_atom_types[p2]}-{sybyl_atom_types[p3]}",
                                             "MMFF94_Atom_Type": f"{mmff_atom_types[p1]}-{mmff_atom_types[p2]}-{mmff_atom_types[p3]}",
                                             "reference_angle": ref_angle,
                                             "k_a": k}

            elif force_type == 'PeriodicTorsionForce':
                torsion_dict = {}
                for i in range(force.getNumTorsions()):
                    p1, p2, p3, p4, periodicity, phase, k = force.getTorsionParameters(i)

                    if (p1, p2, p3, p4) not in torsion_dict:
                        torsion_dict[(p1, p2, p3, p4)] = [0, 0, 0, 0, 0, 0]
                    torsion_dict[(p1, p2, p3, p4)][periodicity - 1] = (k, phase)
                for key, value in torsion_dict.items():
                    df_et.loc[len(df_et)] = {"Atom_Index": f"{key[0]}-{key[1]}-{key[2]}-{key[3]}",
                                             "Sybyl_Atom_Type": f"{sybyl_atom_types[key[0]]}-{sybyl_atom_types[key[1]]}-{sybyl_atom_types[key[2]]}-{sybyl_atom_types[key[3]]}",
                                             "MMFF94_Atom_Type": f"{mmff_atom_types[key[0]]}-{mmff_atom_types[key[1]]}-{mmff_atom_types[key[2]]}-{mmff_atom_types[key[3]]}",
                                             "k_t_1": value[0],
                                             "k_t_2": value[1],
                                             "k_t_3": value[2],
                                             "k_t_4": value[3],
                                             "k_t_5": value[4],
                                             "k_t_6": value[5]}

            elif force_type == 'NonbondedForce':
                for i in range(force.getNumParticles()):
                    charge, sigma, epsilon = force.getParticleParameters(i)
                    df_enb.loc[len(df_enb)] = {"Atom_Index": i,
                                               "Sybyl_Atom_Type": sybyl_atom_types[i],
                                               "MMFF94_Atom_Type": mmff_atom_types[i],
                                               "charge": charge,
                                               "sigma": sigma,
                                               "epsilon": epsilon}

    except Exception as e:
        print(f"Error processing {dataset_mol2_file}: {e}")
        return

    # Save the dataframes
    df_eb.to_csv(eb_path, index=False)
    df_ea.to_csv(ea_path, index=False)
    df_et.to_csv(et_path, index=False)
    df_enb.to_csv(enb_path, index=False)


def inference_and_save_parameters(dataset_path:str, csv_path:str) -> None:
    """
    Performs inference using Espaloma for all MOL2 files in a dataset path
    and saves the extracted parameters to CSV files using multiprocessing.
    Args:
        dataset_path: Path to the directory containing MOL2 dataset files.
        csv_path: Directory path to save the output CSVs.
    """
    os.makedirs(csv_path, exist_ok=True)
    dataset_all = glob.glob(os.path.join(dataset_path, "*.mol2"))

    print(f"data path: {dataset_path}\n"
          f"csv path: {csv_path}\n"
          f"Total number of datasets: {len(dataset_all)}")

    with Pool(processes=MULTIPROCESSING_CPU_COUNT) as pool:
        pool.map(partial(predict_save_parameters, csv_path=csv_path), dataset_all)


def main():
    inference_and_save_parameters(MOL2_DIR, RAW_CSV_DIR)
    integrate_all_csv(RAW_CSV_DIR, INTEGRATED_DIR)
    generate_final_condensation_table(INTEGRATED_DIR, FINAL_CONDENSATION_TABLE_PATH)


if __name__ == "__main__":
    main()