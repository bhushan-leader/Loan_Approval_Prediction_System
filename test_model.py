import pickle
import os

MODEL_PATH = os.path.join("model", "loan_model.pkl")

print("Model Path:", MODEL_PATH)
print("File Exists:", os.path.exists(MODEL_PATH))

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    print("✅ Model Loaded Successfully")
    print("Model Type:", type(model))

except Exception as e:
    print("❌ Error Loading Model:")
    print(e)