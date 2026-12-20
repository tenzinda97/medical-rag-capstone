
import json
from pathlib import Path

target_id = "26cca05b-82f8-e191-e063-6394a90a56bd"

# Locate the downloaded FDA JSON file
files = list(Path("data").rglob("*.json"))

for file_path in files:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        records = data.get("results", [])
    elif isinstance(data, list):
        records = data
    else:
        continue

    for drug in records:
        if drug.get("id") == target_id:
            print("Found matching FDA label!")
            print("Drug:", drug.get("openfda", {}).get("brand_name", ["Unknown"])[0])
            print("\nDrug Interactions:\n")
            print("\n".join(drug.get("drug_interactions", []))[:1500])
            raise SystemExit
print("Matching FDA label not found.")
