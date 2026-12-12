# Reproducing the experiments

Run the installation and data acquisition commands in the main README from the repository root. The archived Python lock targets Windows x64. The study used PyTorch 2.11.0 with CUDA 12.8 and an RTX 4060 Laptop GPU. The reference training entry points check the GPU model. CPU verification and the web demo do not require a GPU.

## Verify the saved models

```powershell
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe -m rul validate
.\.venv\Scripts\python.exe scripts/verify_scores.py
```

The score check loads all nine checkpoints and their fitted scalers, predicts from the last observation of each test engine, and verifies the per-seed RMSE, MAE and R² against the archived table. The original GPU timings remain in the CSV.

## Replay training in a new directory

From the root after acquisition, create a separate working directory. The relative paths are part of the frozen experiment. Keep the versioned evidence in place.

```powershell
$root = (Get-Location).Path
$python = (Resolve-Path .venv/Scripts/python.exe).Path
$env:PYTHONPATH = (Resolve-Path src).Path
if (Test-Path replay) { throw 'Choose a fresh replay directory.' }
New-Item -ItemType Directory replay/configs -Force | Out-Null
Copy-Item configs/*.toml replay/configs/
Copy-Item data replay/ -Recurse
Push-Location replay
try {
    & $python -m rul prepare
    if ($LASTEXITCODE) { throw 'Preparation failed' }
    & $python -m rul.baseline
    if ($LASTEXITCODE) { throw 'Baseline failed' }
    Copy-Item "$root/runs/lot3-baseline/reproducibility.json" runs/lot3-baseline/
    & $python -m rul.lot4
    if ($LASTEXITCODE) { throw 'Search failed' }
    & $python -m rul.lot4_figures --freeze configs/lot5-finalists.json
    if ($LASTEXITCODE) { throw 'Freezing finalists failed' }
    foreach ($stage in 'audit','train','evaluate') {
        & $python -m rul.final_evaluation $stage
        if ($LASTEXITCODE) { throw "Final stage failed: $stage" }
    }
    & $python -m rul.final_figures
} finally { Pop-Location }
```

The search checks the replayed baseline prediction hashes against the preserved reproducibility record before consuming them. Exact prediction fingerprints depend on the recorded hardware and numerical stack. A new run writes new timing measurements and freezes its own validation manifest.

## Reproduce the ONNX export and browser comparison

Use a separate CPU environment for export. These commands read the nine archived checkpoints, select seed 34, and write the new files into a separate directory. The browser probe below uses the shipped reference graphs and fixtures.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
uv sync --project deployment --locked --python 3.12.16
.\deployment\.venv\Scripts\python.exe deployment/export_onnx.py --output replay/onnx --evidence replay/parity
npm.cmd --prefix deployment ci --ignore-scripts
npm.cmd --prefix deployment run build
npm.cmd --prefix deployment test
```

The probe uses Microsoft Edge by default. To test the full local application in an embedded page, build the frontend using the main README and run `node turbofan-ai/tests/iframe.mjs` with Chrome installed.
