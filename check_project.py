"""Quick project health check script."""
import json, os

ROOT = os.path.dirname(os.path.abspath(__file__))

print("=" * 60)
print("  FairICU Project Health Check")
print("=" * 60)

# Check notebooks
print("\n--- NOTEBOOKS ---")
nb_dir = os.path.join(ROOT, "notebooks")
for nb in sorted(os.listdir(nb_dir)):
    if nb.endswith(".ipynb"):
        path = os.path.join(nb_dir, nb)
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        cells = data.get("cells", [])
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        md_cells = [c for c in cells if c["cell_type"] == "markdown"]
        size_kb = os.path.getsize(path) // 1024
        print(f"  {nb}: {len(cells)} cells ({len(code_cells)} code, {len(md_cells)} markdown), {size_kb}KB")

# Check models
print("\n--- SAVED MODELS ---")
models_dir = os.path.join(ROOT, "models")
model_files = [f for f in os.listdir(models_dir) if os.path.isfile(os.path.join(models_dir, f))]
if model_files:
    for f in sorted(model_files):
        size = os.path.getsize(os.path.join(models_dir, f))
        print(f"  {f}: {size // 1024}KB")
else:
    print("  (none yet - notebooks not executed)")

# Check results
print("\n--- RESULTS ---")
results_dir = os.path.join(ROOT, "results")
result_files = [f for f in os.listdir(results_dir) if os.path.isfile(os.path.join(results_dir, f))]
if result_files:
    for f in sorted(result_files):
        print(f"  {f}")
else:
    print("  (none yet - notebooks not executed)")

# Check figures
print("\n--- FIGURES ---")
fig_dir = os.path.join(ROOT, "figures")
total_figs = 0
for sub in sorted(os.listdir(fig_dir)):
    sub_path = os.path.join(fig_dir, sub)
    if os.path.isdir(sub_path):
        figs = [f for f in os.listdir(sub_path) if os.path.isfile(os.path.join(sub_path, f))]
        total_figs += len(figs)
        status = f"{len(figs)} figures" if figs else "(empty)"
        print(f"  figures/{sub}/: {status}")
print(f"  Total figures: {total_figs}")

# Check src modules
print("\n--- SRC MODULES ---")
src_dir = os.path.join(ROOT, "src")
for f in sorted(os.listdir(src_dir)):
    if f.endswith(".py"):
        size = os.path.getsize(os.path.join(src_dir, f))
        print(f"  {f}: {size // 1024}KB")

# Try importing all modules
print("\n--- IMPORT CHECK ---")
import sys
sys.path.insert(0, ROOT)
modules = ["config", "data_loader", "preprocessing", "evaluation", "fairness", "visualization", "explainability"]
for mod in modules:
    try:
        __import__(f"src.{mod}")
        print(f"  src.{mod}: OK")
    except Exception as e:
        print(f"  src.{mod}: FAILED - {e}")

print("\n" + "=" * 60)
print("  SUMMARY")
print("=" * 60)
nb_count = len([f for f in os.listdir(nb_dir) if f.endswith(".ipynb")])
print(f"  Notebooks:  {nb_count}/7 created")
print(f"  Models:     {len(model_files)} saved")
print(f"  Results:    {len(result_files)} files")
print(f"  Figures:    {total_figs} generated")
print(f"  Status:     {'Notebooks need execution' if total_figs == 0 else 'Some notebooks executed'}")
