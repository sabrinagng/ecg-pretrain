import os
import numpy as np
from scipy.io import loadmat
import h5py

input_dir = "/root/autodl-tmp/wECG_dataset"     # modify this
output_dir = "/root/autodl-tmp/wECG_dataset_npy"  # modify this

os.makedirs(output_dir, exist_ok=True)

def load_mat_file(path):
    """
    Loads both v7.3 MAT files (HDF5) and older MAT formats.
    Returns a dictionary of variables.
    """
    try:
        # Try standard MAT file (non-HDF5)
        data = loadmat(path)
        # Remove meta-keys
        data = {k: v for k, v in data.items() if not k.startswith("__")}
        return data
    except NotImplementedError:
        # Handle v7.3 MAT (HDF5 format)
        data = {}
        with h5py.File(path, "r") as f:
            for key in f.keys():
                data[key] = np.array(f[key])
        return data


for filename in os.listdir(input_dir):
    if filename.endswith(".mat"):
        mat_path = os.path.join(input_dir, filename)
        print(f"Processing {mat_path} ...")

        # Load MAT file
        mat_data = load_mat_file(mat_path)

        # Save each variable inside the MAT file individually
        for key, value in mat_data.items():
            npy_filename = f"{filename.replace('.mat','')}_{key}.npy"
            npy_path = os.path.join(output_dir, npy_filename)
            
            np.save(npy_path, value)
            print(f"   Saved: {npy_path}")

print("✅ Conversion completed!")
