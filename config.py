"""Loads per-clinic JSON config from clinics/. Adding a clinic = dropping a new JSON file here."""
import json
import os

CLINICS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "clinics")

REQUIRED_FIELDS = [
    "clinic_id", "clinic_name", "category", "about", "differentiators",
    "treatments", "locations", "financing_options",
]


def list_clinics():
    if not os.path.isdir(CLINICS_DIR):
        return []
    ids = []
    for fname in sorted(os.listdir(CLINICS_DIR)):
        if fname.endswith(".json"):
            ids.append(fname[:-5])
    return ids


def load_clinic(clinic_id):
    path = os.path.join(CLINICS_DIR, f"{clinic_id}.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    missing = [field for field in REQUIRED_FIELDS if field not in data]
    if missing:
        raise ValueError(f"clinic config '{clinic_id}' is missing fields: {missing}")
    return data
