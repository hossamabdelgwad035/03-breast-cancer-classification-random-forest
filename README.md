# Breast Cancer Classification Using Random Forest

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![Random Forest](https://img.shields.io/badge/Model-Random%20Forest-008577)

## Project overview

An interactive Streamlit application for exploring Random Forest classification on the Breast Cancer Wisconsin Diagnostic dataset. The project preserves the course implementation and adds browser-tested experiments, standalone training-only cross-validation, recorded evaluation output, and reproducible visualizations.

**This project is an educational machine learning benchmark, not a clinically validated diagnostic tool.**

## 20 AI Projects Challenge — Project 03/20

This is Project 03 of a 20-project challenge covering **10 Machine Learning and 10 Deep Learning projects**. It focuses on tree ensembles, classification metrics, evaluation design, and Docker execution.

## Problem statement

Predict whether a sample is malignant or benign using numeric cell-nucleus measurements. Assess both overall classification performance and malignant-class errors rather than relying on accuracy alone.

## Project objectives

- Understand and preserve the original course application.
- Investigate tree count through actual Streamlit interactions.
- Separate exploratory application results from training-CV model selection.
- Reproduce evaluation inside Docker and document evidence and limitations.

## Dataset description

The application uses scikit-learn's bundled `load_breast_cancer(as_frame=True)` dataset; no separate dataset download is required at application runtime.

| Property | Recorded value |
|---|---|
| Samples / numeric features | 569 / 30 |
| Malignant | Label 0; 212 samples (37.26%) |
| Benign | Label 1; 357 samples (62.74%) |
| Missing feature values | 0 |

Features summarize ten morphology measurements using mean, standard error, and worst-value statistics. Inputs are tabular measurements, not raw images. **Malignant (label 0) is the positive class** in the added evaluation.

## Random Forest algorithm

Random Forest combines decision trees trained on bootstrap samples, considering random feature subsets at splits. Scikit-learn averages class probabilities across trees and predicts the class with the highest average probability. More trees can stabilize estimates but increase computational cost; improved test performance is not guaranteed.

## Application features

- Trees slider from 10 to 300, default 100, integer step 1.
- Test accuracy and a class-labeled confusion matrix.
- Top ten impurity-based feature importances.
- Test-sample selection with predicted and actual class names.

The script trains again on widget interactions. It does not provide custom patient inputs, model persistence, or clinical decision support.

## Technologies and tools

Python, scikit-learn, Streamlit, pandas, NumPy, Matplotlib, Docker Desktop, Windows PowerShell, and WSL2. The recorded evaluation image contained Python **3.11.18**, scikit-learn **1.9.1**, pandas **3.1.2**, and NumPy **2.4.6**.

## Original application configuration

```python
train_test_split(d.data, d.target, random_state=0)
RandomForestClassifier(n_estimators=n, random_state=0)
```

The default split is 75/25, shuffled without stratification: **426 training samples and 143 test samples**. All other forest parameters use library defaults, including Gini impurity, bootstrap sampling, `max_features="sqrt"`, and `max_depth=None`. All 30 features are used, with no scaling, imputation, or feature selection.

## Experimental results

Phase 5 tested the actual browser slider; Phase 6 Section A reproduced every recorded accuracy and confusion matrix. Matrices use actual rows and predicted columns, both ordered `[malignant, benign]`.

| Trees | Accuracy | Confusion matrix | Correct | Incorrect |
|---:|---:|---|---:|---:|
| 10 | 95.10% | `[[52,1],[6,84]]` | 136 | 7 |
| 50 | 96.50% | `[[51,2],[3,87]]` | 138 | 5 |
| **100 (default)** | **97.20%** | `[[52,1],[3,87]]` | **139** | **4** |
| 200 | 97.20% | `[[52,1],[3,87]]` | 139 | 4 |
| 300 | 97.20% | `[[52,1],[3,87]]` | 139 | 4 |

The app displays rounded fractions such as `0.972`; percentages above use the full recorded accuracies. Errors decreased through 100 trees, with no further aggregate improvement at 200 or 300. These are exploratory experiments using the same test set, not independent final model selection.

![Original application accuracy](evaluation_plots/original-app-accuracy.png)

## Standalone evaluation methodology

`evaluate_model.py` separates original reproduction (Section A) from standalone evaluation (Section B):

- Stratified 80/20 split with `random_state=42`: **455 training / 114 held-out test samples**.
- Training classes: 170 malignant, 285 benign; test classes: 42 malignant, 72 benign.
- Five-fold `StratifiedKFold(shuffle=True, random_state=42)` on training data only.
- Candidates: 10, 50, 100, 200, 300 trees; forest `random_state=42`, remaining parameters unchanged from library defaults.
- Malignant precision, recall, and F1 use `pos_label=0`.
- ROC-AUC aligns malignant probabilities with the binary target `y == 0`.

## Model selection and cross-validation

Selection uses the **highest mean training-CV malignant F1**. Exactly equal scores favor fewer trees. Held-out test scores are not used for selection. The selected candidate was **300 trees**; there was no exact tie.

| Trees | Mean CV accuracy | Mean malignant precision | Mean malignant recall | Mean malignant F1 | F1 SD | Mean ROC-AUC |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 95.60% | 93.19% | 95.29% | 94.17% | 0.020745 | 0.984830 |
| 50 | 95.60% | 93.69% | 94.71% | 94.16% | 0.024177 | 0.989474 |
| 100 | 96.26% | 94.40% | 95.88% | 95.06% | 0.022990 | 0.989577 |
| 200 | 96.26% | 94.93% | 95.29% | 95.03% | 0.022929 | 0.989422 |
| **300** | **96.48%** | **94.98%** | **95.88%** | **95.33%** | **0.022730** | **0.990351** |

Error bars show one population fold SD (`ddof=0`), not confidence intervals or statistical significance.

![CV accuracy](evaluation_plots/cv-accuracy-comparison.png)

![CV malignant F1](evaluation_plots/cv-malignant-f1-comparison.png)

## Final model performance

The selected 300-tree model was fitted on all 455 training samples, then evaluated on the 114 held-out samples.

| Held-out metric | Recorded result |
|---|---:|
| Accuracy | 94.74% |
| Malignant precision | 92.86% |
| Malignant recall | 92.86% |
| Malignant F1 | 92.86% |
| Specificity | 95.83% |
| Balanced accuracy | 94.35% |
| ROC-AUC | 0.9937 |
| Correct / incorrect predictions | 108 / 6 |

**The application's 97.20% and standalone 94.74% are not directly comparable.** They use different split sizes, test samples, class compositions, random seeds, and selection procedures. The difference cannot be attributed solely to tree count or interpreted as model degradation.

ROC-AUC measures probability ranking across thresholds; accuracy measures correct hard classifications. A ROC-AUC of 0.9937 is not 99.37% classification accuracy and does not establish calibrated probabilities.

## Confusion matrix interpretation

| Actual / predicted | Malignant (0) | Benign (1) |
|---|---:|---:|
| Malignant (0) | 39 TP | 3 FN |
| Benign (1) | 3 FP | 69 TN |

Three malignant samples were predicted benign (false negatives), and three benign samples were predicted malignant (false positives). Their class-specific error rates differ: 3/42 versus 3/72. Aggregate output does not identify the cases or explain individual errors.

![Held-out confusion matrix](evaluation_plots/held-out-confusion-matrix.png)

## Feature importance analysis

The selected forest's leading features were `worst perimeter` (0.13734), `worst area` (0.13731), and `worst concave points` (0.11550). Size and boundary-shape descriptors dominate this fit. Impurity-based importance is not causal evidence; correlated features can share importance, and features with more split opportunities can be favored. The model still uses all 30 features.

![Feature importance](evaluation_plots/feature-importance-top10.png)

## Performance versus computational cost

| Training-CV measure | 100 trees | 300 trees |
|---|---:|---:|
| Mean accuracy | 96.2637% | 96.4835% |
| Mean malignant F1 | 95.0604% | 95.3322% |
| Mean fit time per fold | 0.228901339 s | 0.776743746 s |

300 trees improved mean F1 by **0.2718 percentage points**, at approximately **3.39 times** the measured fit cost. Mean recall was unchanged. This modest difference does **not establish statistical superiority**: only one CV partitioning scheme was used, folds share training samples, and no inferential comparison was performed. 300 trees is the winner under this selection rule, not a universally optimal setting.

The final 300-tree fit took 0.795577601 s; class prediction took 0.050370700 s, with probability prediction timed separately at 0.047101200 s. Timings are single-run wall-clock measurements, not application response-time benchmarks.

![Training time comparison](evaluation_plots/training-time-comparison.png)

## Application screenshots

Default configuration, captured from the actual application:

![Default application with 100 trees](screenshots/trees-100-default.png)

Other experiments: [10 trees](screenshots/trees-010.png), [50 trees](screenshots/trees-050.png), [200 trees](screenshots/trees-200.png), [300 trees](screenshots/trees-300.png). Application screenshots are cropped to exclude browser tabs, toolbars, and account identifiers while preserving the original application content and Windows activation watermark.

## Evaluation visualizations

The six comparison and interpretation plots above and the [held-out classification metrics plot](evaluation_plots/held-out-classification-metrics.png) are generated from saved output, with white backgrounds and 300 DPI. No models are trained by the plotting script.

See [the complete technical analysis](results_analysis.md), [recorded evaluation output](evaluation_results.txt), [evaluation script](evaluate_model.py), and [visualization script](visualize_results.py) for full details and verification boundaries.

## Project structure

```text
3-breast-cancer-rf/
├── app.py                       # Original course application
├── Dockerfile                   # Original container definition
├── requirements.txt             # Original dependencies
├── .dockerignore                # Original build exclusions
├── .gitignore                   # Local artifacts and secrets exclusions
├── evaluate_model.py            # Reproduction and standalone evaluation
├── evaluation_results.txt        # Recorded evaluation output
├── visualize_results.py         # Saved-result validation and plotting
├── results_analysis.md          # Detailed analysis
├── README.md
├── screenshots/
│   ├── trees-010.png
│   ├── trees-050.png
│   ├── trees-100-default.png
│   ├── trees-200.png
│   └── trees-300.png
└── evaluation_plots/
    ├── original-app-accuracy.png
    ├── cv-accuracy-comparison.png
    ├── cv-malignant-f1-comparison.png
    ├── training-time-comparison.png
    ├── held-out-confusion-matrix.png
    ├── feature-importance-top10.png
    └── held-out-classification-metrics.png
```

## Installation and execution using Docker

Prerequisites: Docker Desktop running Linux containers with WSL2, PowerShell, and an available host port 8503. Run commands from this project directory. These build and run commands succeeded during the recorded execution; they are not automatically rerun by this documentation.

```powershell
docker build -t breast-cancer-rf:1.0 .
docker run -d --name breast-cancer-app -p 127.0.0.1:8503:8501 breast-cancer-rf:1.0
```

The application container remains running to serve the interface. Host port **8503** maps to container port **8501**. If `breast-cancer-app` already exists from this project run, use the existing container rather than repeating `docker run` with the same name.

Open [http://localhost:8503](http://localhost:8503) in a browser. Availability checks used:

```powershell
docker logs --timestamps breast-cancer-app
Invoke-WebRequest -Uri 'http://localhost:8503' -UseBasicParsing
Invoke-WebRequest -Uri 'http://localhost:8503/_stcore/health' -UseBasicParsing
```

Both URLs returned HTTP 200; health returned `ok` in the recorded check. This localhost URL is not a public deployment. Other project containers use host ports 8501 and 8502 and are not required for this application.

The original requirements are not fully pinned, and the base image tag is mutable. Future image rebuilds may install different dependency versions and need not reproduce identical results. The recorded image ID was `sha256:7eee5127c33f99d6e1f9fea0d7358520d993e8ef88196b4ef2ae66505d0b4864`.

## Standalone evaluation reproduction

The evaluation container is a temporary batch process, separate from the running application. It publishes no ports, mounts only the script read-only, and removes itself on exit. The following command sequence was used successfully. **It retrains models and overwrites `evaluation_results.txt`; the committed/retained output represents the recorded run.** Timing values will vary.

```powershell
$ErrorActionPreference = 'Stop'
$evaluationPath = Join-Path (Get-Location).Path 'evaluate_model.py'
docker run --rm --name breast-cancer-eval-phase6 --mount "type=bind,source=$evaluationPath,target=/app/evaluate_model.py,readonly" breast-cancer-rf:1.0 python -B -u /app/evaluate_model.py 2>&1 | Tee-Object -FilePath evaluation_results.txt
$evaluationExitCode = $LASTEXITCODE
Write-Output "EVALUATION_EXIT_CODE=$evaluationExitCode"
```

The recorded exit code was 0. `-B` disables bytecode output. The script reports versions, class distributions, fold scores, selected parameters, metrics, and timings.

## Visualization reproduction

The following command was tested successfully using the existing image and directories. It reads the script and saved evaluation output through read-only mounts, writes only plot files, publishes no ports, and disables networking. **Rerunning it overwrites the seven PNG files.**

```powershell
$projectPath = (Get-Location).Path
docker run --rm --name breast-cancer-plots-phase7 --network none --mount "type=bind,source=$projectPath\visualize_results.py,target=/app/visualize_results.py,readonly" --mount "type=bind,source=$projectPath\evaluation_results.txt,target=/app/evaluation_results.txt,readonly" --mount "type=bind,source=$projectPath\evaluation_plots,target=/app/evaluation_plots" -e MPLCONFIGDIR=/tmp/matplotlib breast-cancer-rf:1.0 python -B -u /app/visualize_results.py
$plotExitCode = $LASTEXITCODE
Write-Output "PLOT_EXIT_CODE=$plotExitCode"
```

The recorded final exit code was 0. The script validates saved matrix-derived metrics, CV accuracy summaries, and the selection rule before plotting. It handles Windows line endings and UTF-16 or UTF-8 output.

## Key learning outcomes

- Docker separates application runtime from temporary evaluation jobs.
- Positive-class encoding must be explicit, especially when malignant is label 0.
- Training-only CV supports model selection without using held-out test scores.
- Accuracy, malignant recall, F1, and ROC-AUC answer different questions.
- More trees can increase cost without meaningful evidence of better generalization.
- Preserved source hashes and recorded output improve traceability.

## Limitations

The dataset is small and moderately imbalanced, and evaluation uses one split and one five-fold CV configuration. Prior exploratory experiments used this same dataset, so the new held-out split is **not completely independent external validation**. The winning CV score is also subject to selection optimism.

There is no external validation, probability calibration, subgroup assessment, threshold optimization, or statistical superiority test. Timings were measured once. Raw probabilities and individual fold F1 values were not saved, so ROC-AUC and F1 summaries cannot be independently reconstructed from the aggregate matrices alone. The application retrains on interactions and has no caching or saved-model deployment workflow.

## Future improvements

Evaluate repeated or nested stratified CV, an external dataset, a dummy baseline, training-only threshold selection, calibration, case-level errors, permutation importance, and repeated timing benchmarks. Keep these extensions separate from the preserved course implementation.

## Project credits

The original course supplied `app.py`, `Dockerfile`, `requirements.txt`, and `.dockerignore`; these files are preserved unchanged. The challenge work adds Docker build/run verification, browser functional testing and screenshots, standalone evaluation, recorded results, visualizations, analysis, and documentation. No course author, repository URL, or license is asserted because none was verified in the supplied project materials. Dataset access is provided by scikit-learn's Breast Cancer Wisconsin Diagnostic loader.
