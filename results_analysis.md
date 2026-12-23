# Project 03: Random Forest Breast Cancer Classification Results

## Scope and evidence

This report analyzes the actual Phase 5 browser experiments and Phase 6 output in `evaluation_results.txt`. The original application, Dockerfile, requirements, screenshots, evaluation script, and evaluation results are preserved. No models were retrained to produce this report or its visualizations. This is an educational benchmark, not a clinically validated diagnostic system.

## Dataset

The scikit-learn Breast Cancer Wisconsin Diagnostic dataset contains 569 samples and 30 numeric features, with no missing feature values in the evaluated copy. Labels are **0 = malignant** (212 samples, 37.26%) and **1 = benign** (357 samples, 62.74%). Malignant is explicitly the positive class throughout this report. Features describe cell-nucleus morphology; ten underlying measurements have mean, standard-error, and worst-value summaries. These are tabular measurements, not raw images.

## Original application configuration and exploratory results

The application loads the dataset with `as_frame=True`, calls `train_test_split(..., random_state=0)` with library defaults, and fits `RandomForestClassifier(n_estimators=n, random_state=0)`. The default split is 75/25 without stratification: 426 training samples (159 malignant, 267 benign) and 143 test samples (53 malignant, 90 benign). The slider supports integers 10 through 300, defaults to 100, and has implicit step 1. All other forest parameters retain library defaults, including Gini impurity, bootstrap sampling, `max_features='sqrt'`, and unrestricted maximum depth. There is no scaling, imputation, or feature selection. Training reruns on widget interactions.

Matrices below have actual classes on rows and predicted classes on columns, both ordered `[malignant, benign]`; thus their layout is `[[TP, FN], [FP, TN]]`.

| Trees | Full accuracy (%) | Application display | Matrix | Correct / incorrect | Malignant precision / recall / F1 (%) | Specificity (%) |
|---:|---:|---:|---|---|---|---:|
| 10 | 95.1049 | 0.951 | [[52,1],[6,84]] | 136 / 7 | 89.6552 / 98.1132 / 93.6937 | 93.3333 |
| 50 | 96.5035 | 0.965 | [[51,2],[3,87]] | 138 / 5 | 94.4444 / 96.2264 / 95.3271 | 96.6667 |
| 100 | 97.2028 | 0.972 | [[52,1],[3,87]] | 139 / 4 | 94.5455 / 98.1132 / 96.2963 | 96.6667 |
| 200 | 97.2028 | 0.972 | [[52,1],[3,87]] | 139 / 4 | 94.5455 / 98.1132 / 96.2963 | 96.6667 |
| 300 | 97.2028 | 0.972 | [[52,1],[3,87]] | 139 / 4 | 94.5455 / 98.1132 / 96.2963 | 96.6667 |

All five accuracies and matrices were reproduced exactly to the saved precision in Phase 6 Section A. Increasing trees from 10 to 100 reduced total errors from seven to four; 200 and 300 did not improve these aggregate test metrics. Recall did not improve monotonically: 50 trees produced two false negatives rather than one. Equal matrices do not establish identical misclassified sample identities.

Browser checks confirmed updates to the slider, matrix, accuracy, feature-importance chart, and test-sample prediction. No application errors were observed. Screenshots are in `screenshots/`. These experiments repeatedly inspected one test set and must not be treated as independent final hyperparameter selection.

![Original application accuracy](evaluation_plots/original-app-accuracy.png)

## Standalone methodology and model selection

Section B uses an 80/20 stratified split with `random_state=42`: 455 training samples (170 malignant, 285 benign) and 114 held-out samples (42 malignant, 72 benign). Five-fold `StratifiedKFold(shuffle=True, random_state=42)` runs exclusively within the training set. Each validation fold contains 91 samples. Forests use `random_state=42`; only `n_estimators` varies, and remaining parameters retain library defaults. Cross-validation executes serially (`n_jobs=1`).

The predeclared selection rule is the **highest mean training cross-validation malignant F1**, with fewer trees winning exactly equal scores. Held-out performance is not used for selection. Precision, recall, and F1 explicitly use `pos_label=0`. ROC-AUC uses the probability column corresponding to `classes_ == 0` against a binary target that is true when the original label is 0.

## Cross-validation results

Scores below use the 0–1 scale. Standard deviations describe fold variability with `ddof=0`; they are not confidence intervals or standard errors.

| Trees | Accuracy mean ± SD | Malignant precision | Malignant recall | Malignant F1 mean ± SD | Mean ROC-AUC | Mean fit time (s) |
|---:|---|---:|---:|---|---:|---:|
| 10 | 0.956044 ± 0.015541 | 0.931942 | 0.952941 | 0.941737 ± 0.020745 | 0.984830 | 0.027537155 |
| 50 | 0.956044 ± 0.018388 | 0.936915 | 0.947059 | 0.941582 ± 0.024177 | 0.989474 | 0.172106266 |
| 100 (original default count) | 0.962637 ± 0.017855 | 0.943968 | 0.958824 | 0.950604 ± 0.022990 | 0.989577 | 0.228901339 |
| 200 | 0.962637 ± 0.017855 | 0.949336 | 0.952941 | 0.950344 ± 0.022929 | 0.989422 | 0.497652245 |
| 300 (selected) | 0.964835 ± 0.017582 | 0.949787 | 0.958824 | 0.953322 ± 0.022730 | 0.990351 | 0.776743746 |

| Trees | Fold 1 accuracy | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.967033 | 0.945055 | 0.934066 | 0.956044 | 0.978022 |
| 50 | 0.967033 | 0.956044 | 0.923077 | 0.956044 | 0.978022 |
| 100 | 0.967033 | 0.956044 | 0.934066 | 0.967033 | 0.989011 |
| 200 | 0.967033 | 0.956044 | 0.934066 | 0.967033 | 0.989011 |
| 300 | 0.967033 | 0.967033 | 0.934066 | 0.967033 | 0.989011 |

300 trees wins with mean malignant F1 **0.953321894796**; no exact tie occurred.

![CV accuracy](evaluation_plots/cv-accuracy-comparison.png)

![CV malignant F1](evaluation_plots/cv-malignant-f1-comparison.png)

## Performance versus computational cost: 100 versus 300 trees

Compared with 100 trees, 300 trees improved mean CV malignant F1 from 0.950603599299 to 0.953321894796: **0.0027183**, or **0.2718 percentage points**. Mean accuracy increased by 0.2198 percentage points, while mean malignant recall remained 0.958823529412. Mean ROC-AUC increased by approximately 0.000774.

Mean CV fit time increased from **0.228901339 s** to **0.776743746 s**, approximately **3.39 times** the measured cost (0.547842407 s additional per fold). These are measured fold fit times, not application response times or full-dataset training benchmarks. Hardware load, warm-up, and execution order can influence timing; no timing repetitions or uncertainty estimates were collected. The selected 300-tree final fit on all 455 training samples took 0.795577601 s. A comparable full-training-set 100-tree fit was not measured in this protocol.

The modest improvement does **not establish statistical superiority**. Fold F1 SDs are about 0.023, folds have overlapping training data, only one partitioning scheme was evaluated, and no appropriate inferential comparison was performed. Overlapping error bars alone are not a hypothesis test. The original 100-tree default remains a reasonable lower-cost reference, while 300 trees is the winner under the specified selection rule, not a universally optimal configuration.

![Training time](evaluation_plots/training-time-comparison.png)

## Selected model: held-out test results

After selection, a 300-tree forest was fitted on the complete training set and evaluated once under the Section B held-out protocol.

| Metric | Value |
|---|---:|
| Accuracy | 0.947368421053 |
| Malignant precision | 0.928571428571 |
| Malignant recall | 0.928571428571 |
| Specificity | 0.958333333333 |
| Malignant F1 | 0.928571428571 |
| Balanced accuracy | 0.943452380952 |
| ROC-AUC | 0.993716931217 |

| Actual / predicted | Malignant (0) | Benign (1) |
|---|---:|---:|
| Malignant (0) | 39 TP | 3 FN |
| Benign (1) | 3 FP | 69 TN |

There were **108 correct predictions and six incorrect predictions**. Accuracy is 108/114. Malignant precision is 39/42, recall is 39/42, specificity is 69/72, and F1 is 78/84. Balanced accuracy is the mean of malignant recall and benign recall. All these quantities agree with the saved output.

| Class / average | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Malignant | 0.928571 | 0.928571 | 0.928571 | 42 |
| Benign | 0.958333 | 0.958333 | 0.958333 | 72 |
| Macro average | 0.943452 | 0.943452 | 0.943452 | 114 |
| Weighted average | 0.947368 | 0.947368 | 0.947368 | 114 |

Class prediction took 0.050370700 s; probability prediction was measured separately at 0.047101200 s.

![Held-out confusion matrix](evaluation_plots/held-out-confusion-matrix.png)

![Held-out metrics](evaluation_plots/held-out-classification-metrics.png)

## False positives and false negatives

A false positive is a benign sample predicted malignant: three of 72 benign samples (4.17%). A false negative is a malignant sample predicted benign: three of 42 malignant samples (7.14%). Equal counts do not imply equal class-specific error rates or equal consequences. In a hypothetical medical setting, missed malignant cases and unnecessary follow-up have different consequences; this benchmark does not quantify those costs or support clinical use.

The saved output contains aggregate counts, not sample identities, individual probabilities, or case-level feature values. Therefore, no claim can be made about which cases failed, why they failed, subgroup behavior, or whether their scores were near a threshold. Such investigations require a separately authorized analysis retaining appropriate per-sample evidence.

## Why 97.20% and 94.74% are not directly comparable

The original application's 97.2028% uses 139 correct predictions out of 143 on a non-stratified seed-0 split, with seed-0 forests. The standalone 94.7368% uses 108 out of 114 on a different, stratified seed-42 split, with a seed-42 forest chosen by training CV. Training size, test sample identities, class composition, model randomness, and selection procedures differ. The difference cannot be attributed solely to tree count, and does not demonstrate that standalone evaluation degraded the model. No paired comparison of both models on the same untouched cases was performed.

The earlier exploratory analysis and Section A reproduction used the same overall dataset, including cases that may now be in Section B's test set. Section B protects its test set from its own CV selection process, but it is **not completely independent external validation**.

## ROC-AUC versus classification accuracy

Accuracy measures the fraction of correct hard class predictions at the classifier's decision rule. ROC-AUC measures ranking discrimination across thresholds: how well malignant probabilities rank malignant cases above benign cases, with ties handled by the metric. ROC-AUC **0.993717 is not 99.37% classification accuracy**, and it can coexist with 94.74% accuracy and six classification errors. It does not establish calibrated probabilities or acceptable threshold-specific error rates. A ROC curve cannot be reconstructed from the saved confusion matrix, so none is fabricated.

## Feature importance

| Feature | Impurity-based importance |
|---|---:|
| worst perimeter | 0.137344284788 |
| worst area | 0.137311771742 |
| worst concave points | 0.115501965785 |
| mean concave points | 0.091774208406 |
| worst radius | 0.084110753247 |
| mean radius | 0.062741499390 |
| mean perimeter | 0.049679648023 |
| mean concavity | 0.044142404550 |
| mean area | 0.040507518957 |
| worst concavity | 0.034837036592 |

Size and boundary-shape descriptors dominate this fitted model. These values summarize training impurity reductions, not causal effects or independent biological significance. Correlated size descriptors can share or substitute importance, and impurity importance can favor features with more split opportunities. Top-ten values are a subset of the full 30-feature importance distribution and need not sum to one. The model still uses all 30 features.

In the original experiments, the leading feature changed from mean concave points at 10 trees to worst perimeter at 50–200 and back to mean concave points at 300. Changes in ranking do not by themselves imply better generalization.

![Top ten importances](evaluation_plots/feature-importance-top10.png)

## Reproducibility, verification, and limitations

Phase 6 ran inside `breast-cancer-rf:1.0` with Python 3.11.18, scikit-learn 1.9.1, pandas 3.1.2, and NumPy 2.4.6. The script explicitly seeds splitting, CV, and forests. The image was not rebuilt for this analysis. Upstream requirement ranges are not fully pinned, so future rebuilt images may use different versions.

`visualize_results.py` parses the actual saved output, checks application accuracy against each confusion matrix, checks CV accuracy mean/SD against saved fold accuracies, checks the selection rule, and recomputes held-out confusion-matrix metrics. ROC-AUC cannot be independently recomputed without saved probabilities; CV F1 means/SDs cannot be independently reconstructed without fold F1 values. Their values are read from the original evaluation output and their scorer definitions are verified in `evaluate_model.py`. The report does not claim stronger verification than the retained evidence supports.

Limitations include a small benchmark from a limited source, moderate class imbalance, a single split and five-fold CV scheme, exploratory reuse of the dataset, selection optimism in the winning CV score, no external validation, no calibration or threshold analysis, no confidence intervals, no subgroup analysis, and single-run timing measurements. Error bars show fold SD, not statistical significance. The plots summarize recorded runs and are not new experiments.

Future work could use repeated or nested stratified CV for selection assessment; an independent external dataset; predeclared error-cost-sensitive metrics and threshold tuning using training-only validation; calibration assessment; a dummy baseline; case-level error analysis; permutation importance with correlated-feature caveats; and repeated performance benchmarks. Any such work should be separate from the preserved course application and require approval before implementation.

## Visualization reproduction

Run `visualize_results.py` using the existing image with the script and saved results mounted read-only and only `evaluation_plots` mounted writable. No model training, network access, or published ports are required. The seven PNG files use a white background and 300 DPI. CV error bars represent one population fold SD; ROC-AUC is explicitly distinguished from hard-classification metrics.
