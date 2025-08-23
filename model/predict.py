import pickle
import sys
import numpy as np
import os
import warnings

# suppress sklearn warnings
warnings.filterwarnings("ignore")

# Get the folder where the script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Build full path to the model
model_path = os.path.join(script_dir, "salary_model.pkl")

with open(model_path, "rb") as f:
    lin_reg = pickle.load(f)

exp = float(sys.argv[1])
salary_pred = lin_reg.predict(np.array([[exp]]))

# Ensure clean float output
print(float(salary_pred[0]))
sys.stdout.flush()
