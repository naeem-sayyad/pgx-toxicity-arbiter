import os

# Define project root
root = "pgx-risk"

# Folder structure
folders = [
    "configs",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/external",
    "notebooks",
    "src/pgxprep",
    "src/pgxmodel",
    "src/rag",
    "src/gan",
    "src/app/templates",
    "src/app/static/css",
    "src/app/static/js",
    "src/app/static/assets",
    "models",
    "logs/data_pipeline",
    "logs/training",
    "reports/figs",
    "reports/tables",
    "scripts",
    "tests"
]

# Create folders
for folder in folders:
    path = os.path.join(root, folder)
    os.makedirs(path, exist_ok=True)
    print(f"[ok] created: {path}")

print("\n✅ Project structure created under:", root)