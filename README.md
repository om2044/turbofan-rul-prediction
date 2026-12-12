# Turbofan RUL Prediction

[Open the live demo](https://huggingface.co/spaces/om440/turbofan-ai) · [Download the illustrated guide (French, PDF)](https://huggingface.co/spaces/om440/turbofan-ai/resolve/main/guide-utilisation-turbofan-ai.pdf)

How many operating cycles does a simulated engine have left? This study uses the last 30 cycles of sensor readings to estimate remaining useful life (RUL). It compares a PyTorch implementation of Sahoo's LSTM with two tuned configurations. The browser demo runs the trained models locally.

![Turbofan AI overview on the deployed site](docs/images/public-overview.png)

## Dataset and methodology

NASA C-MAPSS FD001 provides 100 complete trajectories for training and 100 truncated trajectories for testing. One test target per engine gives the number of cycles from the last observation to simulated failure. The study retains 14 sensor channels. Within each training fold, standardization uses only that fold's training engines. A window advances one cycle at a time. Training targets are capped at 125 cycles. Evaluation uses physical RUL in cycles.

Three engine-disjoint folds contribute one held-out prediction per engine at a saved cutoff. The pooled RMSE determines which configurations proceed to the official test. The same cutoffs also support a comparison of the last window, a historical mean and a mean aligned to the observation cycle. Official labels are opened after model selection and blind prediction.

## System architecture

```mermaid
flowchart TD
  A["NASA C-MAPSS FD001"] --> B["Split training engines into three folds"]
  B --> C["Fit scaler on training engines · 14 sensors"]
  C --> D["Build 30-cycle windows · stride 1"]
  D --> E["Train reference LSTM"]
  D --> F["Grid and random search · equal budgets"]
  E --> G["Select on pooled out-of-fold RMSE"]
  F --> G
  G --> H["Refit finalists · 3 seeds each"]
  H --> I["Official test · 100 engines · paired bootstrap"]
  H --> J["Export seed 34 · ONNX plus scaler"]
  J --> K["Hugging Face Static Space"]
  K --> L["Browser worker · ONNX Runtime Web · WASM"]
  M["Synthetic example or local CSV"] --> L
```

## Model architecture and hyperparameter optimization

Three LSTM layers have 128, 64 and 32 hidden units. The final hidden state feeds two ReLU layers with 96 and 128 units, then a linear output. The baseline uses Adam, an initial learning rate of 0.001 and batches of 128. Each search evaluates six configurations across three folds for ten epochs per fit. Grid 05 uses a learning rate of 0.003 and batches of 64. Random 06 uses approximately 0.001852 and batches of 128.

## Experimental results

Cross-validation pools 100 held-out engine predictions. Official test columns are the means of three independently seeded fits per configuration (34, 83 and 137). The dispersion beside test RMSE is the sample standard deviation across these seeds. RMSE and MAE are in cycles.

| Model | CV RMSE | CV MAE | CV R² | Test RMSE ± SD | Test MAE | Test R² |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 32.86 | 19.98 | 0.628 | 15.07 ± 1.12 | 11.46 | 0.868 |
| Grid 05 | 31.48 | 18.94 | 0.658 | 14.63 ± 0.71 | 11.07 | 0.876 |
| Random 06 | 31.85 | 19.80 | 0.650 | 15.43 ± 0.43 | 11.62 | 0.862 |

Grid 05 reduced mean test RMSE by 0.436 cycles (2.89%). The paired 95% bootstrap interval for Grid 05 minus baseline spans −1.17 to +0.25 cycles across 10,000 resamples of the same test engines. The gain is **not statistically established**. Mean training time per final fit was 17.78 s for baseline, 32.11 s for Grid 05 and 17.91 s for Random 06 on the study GPU. [Validation tables](reports/lot4/validation_metrics.csv) · [Official results](results/comparaison.csv) · [Bootstrap record](runs/lot5a/bootstrap.json)

## Web application

Choose **Try demo data**, select a sensor and observation cycle in **Engine Explorer**, then open **Predict at cycle**. Select **Compare all models** and run inference to see three estimates. The demo trajectories are synthetic. Predictions come from the trained seed 34 models, selected by the smallest predeclared seed independently of test performance. **Model Benchmark** displays the archived experiments.

![Three predictions for the same synthetic observation on the deployed site](docs/images/public-demo-comparison.png)

The React and TypeScript client reads CSV files into browser memory. A worker standardizes each window and passes a float32 tensor of shape `[1, 30, 14]` to ONNX Runtime Web. Across 16 synthetic windows per model, the largest absolute difference among the archived comparisons of PyTorch CPU, ONNX Runtime CPU and browser WASM was 0.000031 cycles, below the 0.0001 tolerance. [CPU comparisons](deployment/evidence/cpu.json) · [Browser comparisons](deployment/evidence/web-chrome.json)

## Repository structure

| Location | Contents |
| :--- | :--- |
| `src/rul/`, `scripts/`, `tests/` | Data processing, model, experiment entry points and tests |
| `configs/`, `data/` | Frozen settings, splits, data source and SHA-256 fingerprints |
| `results/`, `runs/`, `reports/` | Figures, final checkpoints, seed metrics and validation tables |
| `deployment/` | Verified ONNX models, scaler, export code and numerical fixtures |
| `turbofan-ai/` | Browser application source, asset preparation and UI tests |
| `docs/` | Reproduction instructions, references and deployed screenshots |

## Installation and reproduction

The scientific lock targets Windows x64 and Python 3.12.16. From the repository root in PowerShell, install with uv, fetch the three FD001 files, then check the published scores on CPU.

```powershell
uv sync --locked --python 3.12.16
$env:PYTHONPATH = 'src'
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe scripts/acquire_fd001.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/verify_scores.py
```

For the local web app, use Node.js 24 and run the following from the repository root. The asset step verifies the model hashes and collects dependency notices.

```powershell
npm.cmd --prefix turbofan-ai ci
npm.cmd --prefix turbofan-ai test
npm.cmd --prefix turbofan-ai run build
npm.cmd --prefix turbofan-ai run preview
```

The full training protocol has a hardware check for an NVIDIA RTX 4060. Replay instructions cover validation, search, evaluation and ONNX conversion. [Reproducing the experiments](docs/reproduction.md)

## Limitations

FD001 simulates one operating condition and one high-pressure compressor fault mode. Long remaining lifetimes are systematically underestimated for the eleven test engines above the training cap. The validation cutoffs and official test endpoints have different distributions. Results on these engines do not establish transfer to another fleet. This academic demonstration has no certification for aircraft maintenance decisions.

## References and acknowledgements

- NASA Ames provided the FD001 simulation data. [Dataset catalog](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) · [Saxena et al., 2008](https://doi.org/10.1109/PHM.2008.4711414)
- Biswajit Sahoo provided the reference LSTM method ported to PyTorch for this study. [Zenodo](https://doi.org/10.5281/zenodo.5890595) · [Reference implementation](https://github.com/biswajitsahoo1111/rul_codes_open/tree/6744186f62f6ca04118d8d5fb88d428b343f66ff)
- Nimma et al. motivated the industrial maintenance question. Abidi et al. provide complementary context. [Nimma et al., 2024](https://doi.org/10.1109/I-SMAC61858.2024.10714701) · [Abidi et al., 2022](https://doi.org/10.3390/su14063387)

## License

The contributors retain the rights to the original project materials. Sahoo's reference code carries the MIT license. The application build includes the applicable runtime, dependency and font notices. NASA lists no redistribution license for FD001 in its catalog. The acquisition script retrieves the source data separately. [Project rights](LICENSE) · [Sahoo notice](external/rul_codes_open/LICENSE.md) · [ONNX Runtime license](deployment/ONNX-Runtime-LICENSE.txt)
