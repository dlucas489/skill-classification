# CS440 final project · Predicting skills from software issues

The goal is to improve micro-F1 over a split-first SkillScope random forest while matching or improving its micro-precision and micro-recall. Each issue can require multiple skills. The text classifiers use the issue title and description. The final ensemble also uses the repository name to estimate skill frequencies from its training issues. A positive count in a skill column supplies a training label.

[Class project repository](https://github.com/dlucas489/skill-classification) · [Organizer baseline](https://github.com/nlbse2027/skill-classification) · [Competition dataset](https://huggingface.co/datasets/NLBSE/SkillCompetition)

## Calibrated forest and logistic regression ensemble

The ensemble keeps every skill the corrected forest predicted on the original 614 test issues. Its micro-precision was **83.00%**, micro-recall **35.60%**, and micro-F1 **49.83%**. The corrected forest scored 82.03%, 18.69%, and 30.44%, respectively. The original test set had already been examined in earlier experiments.

The ensemble keeps every skill predicted by the corrected forest. It adds a skill when a partially weighted text classifier supplies enough evidence. Keeping every forest prediction preserves recall. Matching forest precision requires the additional predictions themselves to be at least as precise as the forest.

### Model and selection

- Logistic regression uses word unigrams and bigrams from the cleaned title and body plus character 3–5-grams from the title. For a skill with negative-to-positive training count ratio `r`, the positive-to-negative loss weight ratio is `r ** power`. We tested powers 0, 0.25, 0.5, 0.75, and 1, normalizing the mean weight to one per skill. Only real issues train this classifier.
- Each training partition supplies its own TF-IDF vocabularies, class weights and calibration data. Three grouped subfolds generate out-of-fold LR scores for calibration. We tested raw scores, per-skill sigmoid calibration, and calibration with progressively more context: skill frequency among nearby training texts, a smoothed training frequency for the issue’s repository, and a text-neighbor frequency within that repository. The neighborhood contains up to 15 real training texts. An unseen repository uses the global rate and global neighbors. A skill with fewer than 10 positive or 10 negative calibration examples uses an adjustment for its training class weights. A skill absent from training always receives a negative LR decision.
- We also tested adjusting the calibrated odds when a skill frequently co-occurs in training with a skill the forest already flagged. The adjustment uses the strongest supported association, shrinks it toward the global frequency, and caps the odds multiplier at three. The resulting score is used for the decision. The adjusted score is not a calibrated probability.
- Three outer development folds score 2,456 issues. Inside each outer training partition, the other two blocks exchange training and threshold-tuning roles. Every model, including its calibrators, excludes the issues it predicts. For each candidate we pool the two inner prediction sets, then maximize ensemble micro-F1 subject to the required precision of the **additional** predictions. Common skills (training frequency at least 50%) and other skills get separate cutoffs. Each cutoff ranges from 0.10 to 0.99 in steps of 0.01, with 1.01 disabling additions from that group. The rule requires at least 20 tuning additions or falls back to the forest alone.
- The search compared 300 configurations across weights, calibration methods, use of associations, and six precision targets from 80% to 95%. For the final conservative rule, eligibility required partial weights, calibration, and a tuning target of at least 85% on additions. Among eligible configurations, we preferred maintaining forest precision in every outer fold, then maximized pooled micro-F1. The outer results informed this model choice and are development evidence.

### Development results

All cells are micro percentages on the same pooled outer predictions. The ensemble variants below each use the 85% tuning target. Each row tunes its cutoffs on inner predictions.

| Model | Precision | Recall | F1 |
|---|---:|---:|---:|
| Corrected forest | 79.07 | 20.78 | 32.92 |
| Forest + half-weight LR, raw scores | 79.78 | 26.12 | 39.36 |
| Forest + half-weight LR, sigmoid only | 79.82 | 23.03 | 35.75 |
| Forest + half-weight LR, sigmoid and global neighbors | 80.09 | 24.05 | 36.99 |
| Forest + half-weight LR, both neighborhoods and repository frequency | 81.33 | 32.91 | 46.86 |
| Same model with the association adjustment (selected) | 81.11 | 33.24 | 47.16 |

The selected model added 4,418 correct assignments among 5,213 additions (84.75%). With the same calibration and association adjustment, unweighted LR gave 81.10% / 33.28% / 47.19% and fully balanced LR gave 81.07% / 33.26% / 47.17%. Repository and neighborhood context mattered more than the choice of weight in this comparison.

There is a trade-off even among candidates that preserved forest precision in all three outer folds. The highest pooled precision among calibrated, partially weighted candidates was 81.67% (29.53% recall, 43.37% F1). The highest recall and F1 were 36.46% and 50.18% (80.46% precision), using a less conservative 82.5% target. These are development alternatives. [All candidates and fold results](data/v2/ensemble_cv.json)

### Original validation and frozen rule

The selected rule uses the square root of the balanced class-weight ratio, repository-aware calibration with both text neighborhoods, and the association adjustment. On the original 614 validation issues, cutoffs of 0.77 for common skills and 0.83 for other skills maximized F1 while meeting the 85% target on additions. The ensemble added 1,492 correct assignments among 1,754 additions, reaching 80.25% precision, 35.20% recall, and 48.93% F1 overall. [Frozen selection and input fingerprints](data/v2/ensemble_validation.json)

### Follow-up test results

Commit `05199a1` froze the training and calibration procedure, the 85% target for additions during tuning, and the validation cutoffs. One ensemble configuration was scored on the 614 original test issues after that freeze. Metrics pool all 217 skill decisions per issue.

| Model on original test issues | Micro-precision | Micro-recall | Micro-F1 |
|---|---:|---:|---:|
| Corrected forest | 82.03% | 18.69% | 30.44% |
| Earlier unweighted LR, 0.60 / 0.50 | 76.09% | 30.67% | 43.72% |
| Frozen calibrated ensemble | **83.00%** | **35.60%** | **49.83%** |
| Ensemble gain over forest (percentage points) | **+0.97** | **+16.92** | **+19.39** |

The forest correctly identified 1,671 of 8,943 true issue–skill assignments and made 366 false positives. The ensemble retained all 2,037 forest flags and added 1,799 more, of which 1,513 were correct (84.10%). The additional flags were more precise than the forest’s 82.03% on this set. The ensemble therefore found 3,184 true assignments, with 652 false positives and 5,759 misses. [Frozen test metrics](data/v2/ensemble_test.json) · [All 614 prediction vectors](data/v2/ensemble_test_predictions.csv)

To describe sampling uncertainty within this cohort, we resampled groups of identical cleaned title and description pairs 2,500 times with replacement (seed 42), keeping both models’ predictions paired. The 95% percentile intervals for the ensemble-minus-forest differences were −0.63 to +2.50 points in precision, +15.53 to +18.40 in recall, and +18.01 to +20.77 in F1. The observed result meets the project’s three-metric goal on these issues. The precision interval includes zero. Earlier model comparisons used this same test set, so a fresh cohort would be needed for independent confirmation. Comparisons here use the corrected forest trained on this split.

### Reproduction

Use the pinned v2 database and Python environment described below. Prepare and fit the original forest using the baseline instructions. Generate the grouped forest cache with `experiments.nested_predictions` as described under grouped nested cross-validation. Then run from the repository root:

```sh
python -m experiments.ensemble_development data/v2/skillscope_data_v2.db data/v2 data/v2/nested_predictions.npz data/v2/ensemble_development.npz --jobs 4
python -m experiments.ensemble_policy data/v2/ensemble_development.npz data/v2/ensemble_cv.json
python -m experiments.ensemble_evaluate validation data/v2/skillscope_data_v2.db data/v2 data/v2/baseline_forest.joblib data/v2/ensemble_validation.json
python -m experiments.ensemble_evaluate test data/v2/skillscope_data_v2.db data/v2 data/v2/baseline_forest.joblib data/v2/ensemble_test.json --predictions data/v2/ensemble_test_predictions.csv
```

Test scoring checks the frozen configuration and fingerprints of the input data, fold assignments, forest artifact, and development selection. The predictions CSV contains the repository, PR number, and 217 binary decisions in dataset order.

## Run the first experiment

From the root of a checkout containing `experiments/`, use Python 3.11 with the baseline's pinned dependencies. If your local checkout already has a working Python environment with these packages, activate it and skip the install.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r competition_baseline/requirements.txt
```

Download the pinned v2 release into its own directory. The older local archive has a different set of issues.

```sh
mkdir -p data/v2
curl -fL https://huggingface.co/datasets/NLBSE/SkillCompetition/resolve/0c520b8b6d5482f326e02982d66e986938e01a94/skillscope_data_v2.zip -o data/v2/skillscope_data_v2.zip
unzip -n data/v2/skillscope_data_v2.zip -d data/v2
python experiments/threshold_demo.py data/v2/skillscope_data_v2.db
```

The demo fits a logistic regression on 1,842 issues, checks 614 validation issues, and reserves 614 for later testing. It compares two cutoffs for the same skill, `Logging`. Each correct flag is an issue correctly predicted to need that skill. Precision is the fraction of flags that are correct. Recall is the fraction of actual Logging issues flagged. The final project will evaluate all 217 skill columns together.

## Prepare the baseline training data

From the repository root, run this after installing the dependencies and extracting the v2 database.

```sh
python -m experiments.prepare_baseline data/v2/skillscope_data_v2.db data/v2/issue_splits.csv data/v2/baseline_training.joblib
```

The command reads the saved training IDs, cleans their text with the organizer's baseline, and fits TF-IDF on their titles and descriptions. MLSMOTE uses the organizer's neighbor selection, feature calculation, and label rule with seed 42. The sparse feature matrix stores the real training rows once, followed by the synthetic rows.

| Real training issues | Synthetic examples | Total training rows | TF-IDF features | Skills represented in training |
|---:|---:|---:|---:|---:|
| 1,842 | 184,722 | 186,564 | 1,000 | 137 |

The local bundle contains the fitted `vectorizer`, `X_train`, `y_train`, and the real issue IDs in row order. The columns of `y_train` follow `label_names`. The bundle also records all 217 source label names and the split CSV's SHA-256 digest. Rerunning the command recreates the bundle.

## Train and validate the baseline forest

From the repository root, fit the 100-tree SkillScope random forest on the augmented training bundle. Seed 42 and the organizer's scikit-learn defaults determine the trees. The optional `--jobs` setting controls how many trees fit concurrently.

```sh
python -m experiments.fit_baseline data/v2/baseline_training.joblib data/v2/baseline_forest.joblib --jobs 4
python -m experiments.validate_baseline data/v2/skillscope_data_v2.db data/v2/issue_splits.csv data/v2/baseline_forest.joblib
```

The fitted forest stays in the local worktree. The scorer verifies the split digest, transforms real validation text with the fitted vectorizer, and aligns predictions to all 217 skill columns. Each skill absent from training receives a negative prediction.

| Validation issues | Micro-precision | Micro-recall | Micro-F1 |
|---:|---:|---:|---:|
| 614 | 0.765529 | 0.189990 | 0.304427 |

Micro-averaging pools issue–skill decisions before calculating the metrics. The forest flagged 2,286 assignments and got 1,750 right. The validation issues contained 9,211 actual assignments, so the forest missed 7,461. [Full validation results](data/v2/baseline_validation.json)

## Train and validate the text classifier

From the repository root, train one class-balanced logistic regression per represented skill on the 1,842 real training issues. The command uses the same split, text cleaning, and 1,000-feature training-only TF-IDF as the forest. It requires only the v2 database and split CSV.

```sh
python -m experiments.text_classifier data/v2/skillscope_data_v2.db data/v2/issue_splits.csv data/v2
```

| Model on the 614 validation issues | Micro-precision | Micro-recall | Micro-F1 |
|---|---:|---:|---:|
| Baseline forest | 0.765529 | 0.189990 | 0.304427 |
| Logistic regression, fixed cutoff 0.50 | 0.440817 | 0.567257 | 0.496107 |
| Logistic regression, cutoffs 0.50 (common) / 0.85 (other) | 0.767340 | 0.210183 | 0.329981 |

At the fixed cutoff of 0.50, the text classifier flagged 11,853 issue–skill pairs, of which 5,225 were correct. Recall and F1 improved over the forest, while precision fell below the project target. [Fixed-cutoff validation metrics](data/v2/text_validation.json)

The scores CSV has one row per validation issue, keyed by `Repo Name` and `PR #`. Each of the 217 skill columns holds a score before thresholding. The 80 skills absent from training receive a score of zero. A score at or above its assigned cutoff counts as a positive prediction. [Validation scores](data/v2/text_validation_scores.csv)

### Reproduce the two-cutoff search

Run the search on the saved scores from the repository root. The command prints the winning cutoffs, counts, and validation metrics.

```sh
python -m experiments.tune_cutoffs data/v2/skillscope_data_v2.db data/v2
```

Five skills occur in at least half of the 1,842 real training issues. They share one cutoff, and the other 212 skills share a second. Each cutoff ranges from 0.05 through 0.95 in steps of 0.05. Of the 361 pairs, three matched or exceeded both the forest's unrounded micro-precision and micro-recall. The pair with the highest qualifying validation micro-F1 used 0.50 for the five common skills and 0.85 for the others. It correctly flagged 1,936 assignments, with 587 false positives and 7,275 misses. All three metrics in the table use the same validation issues that selected the cutoffs. [Two-cutoff search result](data/v2/two_cutoff_validation.json)

## Held-out test results

The text classifier improved micro-F1 by 3.32 percentage points and micro-recall by 2.90 points on the 614 held-out issues. Micro-precision fell by 4.55 points, so the classifier missed the project's precision target.

| Model on the 614 test issues | Micro-precision | Micro-recall | Micro-F1 |
|---|---:|---:|---:|
| Baseline forest | 0.820324 | 0.186850 | 0.304372 |
| Logistic regression, frozen cutoffs 0.50 (common) / 0.85 (other) | 0.774789 | 0.215811 | 0.337590 |

The forest found 1,671 of the 8,943 true issue–skill assignments and made 366 false positives. The text classifier found 1,930 and made 561 false positives. Both models were scored on all 217 skills. [Test metrics and counts](data/v2/test_results.json)

To reproduce the comparison, use the fitted forest from the baseline training step. The command refits logistic regression on the original 1,842 real training issues and applies the cutoffs selected on validation. It uses 0.50 for the five skills present in at least half of training issues and 0.85 for the rest.

```sh
python -m experiments.evaluate_test data/v2/skillscope_data_v2.db data/v2 data/v2/baseline_forest.joblib
```

## Grouped nested cross-validation on development issues

| Model on 2,456 outer-fold issues | Micro-precision | Micro-recall | Micro-F1 |
|---|---:|---:|---:|
| Baseline forest | 0.790733 | 0.207843 | 0.329166 |
| Balanced logistic regression, two group cutoffs | 0.767704 | 0.197440 | 0.314099 |
| Unweighted logistic regression, two group cutoffs | 0.782889 | 0.270631 | 0.402221 |
| Unweighted logistic regression, two group cutoffs with a 1-point precision margin | 0.797553 | 0.248132 | 0.378505 |
| Balanced logistic regression, per-skill cutoffs with group fallback | 0.747754 | 0.258169 | 0.383821 |

Metrics pool all outer-fold predictions across 217 skills. For balanced logistic regression, per-skill cutoffs improved recall and F1 over the forest in every outer fold, while precision fell in every fold. They found 1,785 more true assignments and produced 1,138 more false positives overall. The balanced two-cutoff search met both forest targets on inner predictions in fold 1 and used the minimum-shortfall rule in folds 2 and 3. The per-skill search met both targets on inner predictions in all three folds. [Pooled and fold-level results](data/v2/nested_cv.json)

This follow-up uses all 2,456 train and validation issues. The 614 issues from the original test comparison are excluded. Three outer folds reserve each development issue for evaluation once. We group identical cleaned title-plus-description text across repositories, stratify the text groups by repository with seed 42, and keep every group in one fold. The saved assignments identify each issue by repository and PR number. [Fold assignments](data/v2/nested_folds.csv)

For each outer fold, the other two folds take turns serving as the inner training and validation sets. TF-IDF, MLSMOTE, and the 100-tree forest are fitted within each training partition. The class-balanced logistic regressions use only its real issues. Each model fitted on a single fold supplies inner predictions for the other two folds in their respective evaluations. After inner selection, models fitted on both training folds supply predictions for the held-out outer fold.

The two-cutoff search uses the original 0.05–0.95 grid in steps of 0.05. Skills present in at least half of the applicable training partition share the common cutoff. The search maximizes pooled inner micro-F1 among pairs matching or exceeding the inner forest's precision and recall. If none qualify, it minimizes the larger precision or recall shortfall in percentage points, then maximizes F1. Exact ties retain the first pair in ascending grid order.

The per-skill search starts from that pair. A skill needs at least 25 positive and 25 negative examples among the pooled inner validation predictions to receive an individual cutoff. Other skills keep their group cutoff. In alphabetical skill order, the search tries the same grid for one skill at a time, using the same pooled objective. It keeps the current cutoff on ties and stops after a pass without improvement or three passes.

Run both commands from the repository root with the extracted v2 database and the pinned Python environment. The first builds a local cache of fold predictions. The second reproduces the fold assignments, selected cutoffs, and pooled outer-fold metrics.

```sh
python -m experiments.nested_predictions data/v2/skillscope_data_v2.db data/v2/issue_splits.csv data/v2/nested_predictions.npz --jobs 6
python -m experiments.nested_cv data/v2/nested_predictions.npz data/v2
```

### Compare logistic-regression class weights

Removing class balancing improved all three pooled metrics over balanced logistic regression with two cutoffs. Compared with the forest, unweighted logistic regression gained 7.31 percentage points in micro-F1 and 6.28 points in micro-recall, while micro-precision fell by 0.78 points.

The comparison changes only `class_weight` to `None` and retunes the two cutoffs in each fold using the same grid and inner forest targets. The selected pairs (common / other) were 0.65 / 0.50, 0.70 / 0.50, and 0.65 / 0.55 in folds 1–3. All three met both targets on inner predictions. This command uses the committed development-fold assignments and reference metrics. [Class-weight comparison and fold metrics](data/v2/class_weight_comparison.json)

```sh
python -m experiments.compare_class_weights data/v2/skillscope_data_v2.db data/v2
```

### Require a one-point inner precision margin

On the same 2,456 development issues, adding a one-percentage-point margin put pooled outer-fold precision 0.68 points above the forest, recall 4.03 points above, and F1 4.93 points above. With the margin, LR made 428 fewer false positives and recovered 798 fewer true assignments than the original unweighted LR rule. The test issues were excluded from this follow-up.

For each outer fold, the search maximizes inner micro-F1 among cutoff pairs with precision at least 0.01 above that fold's inner forest precision and recall at least equal to its inner forest recall. All three folds had qualifying pairs. The selected cutoffs (common / other) were 0.70 / 0.50, 0.65 / 0.60, and 0.70 / 0.55 in folds 1–3. [Inner floors and fold-level results](data/v2/precision_margin_cv.json)

```sh
python -m experiments.compare_class_weights data/v2/skillscope_data_v2.db data/v2 --precision-margin-pp 1
```

### Follow-up on the original 614 test issues

Unweighted LR was fitted on the original 1,842 training issues. On the 614 validation issues, the one-point rule required at least 77.55% micro-precision and 19.00% micro-recall (compared at full precision). Of 361 cutoff pairs, 34 qualified. The highest qualifying validation micro-F1 was 43.34%, with 77.63% precision and 30.06% recall. Before test scoring, commit `a525069` froze the cutoffs at 0.60 for the five common skills and 0.50 for the other 212. [Validation selection](data/v2/margin_validation.json)

| Model on the same 614 test issues | Micro-precision | Micro-recall | Micro-F1 |
|---|---:|---:|---:|
| Corrected forest | 0.820324 | 0.186850 | 0.304372 |
| Unweighted LR, frozen cutoffs 0.60 / 0.50 | 0.760888 | 0.306720 | 0.437201 |

The frozen LR gained 13.28 percentage points of micro-F1 and 11.99 points of micro-recall over the forest. Precision fell by 5.94 points. LR found 2,743 of the 8,943 true assignments with 862 false positives. The forest found 1,671 with 366 false positives. The earlier balanced LR test comparison was known during development of this follow-up, so these results measure performance on a previously examined test set. [Follow-up test metrics and counts](data/v2/margin_test.json)

The validation command reproduces the committed selection. The test command uses that saved selection, refits the same unweighted LR on training issues only, and compares its predictions with the recorded forest metrics for the same split.

```sh
python -m experiments.evaluate_margin validation data/v2/skillscope_data_v2.db data/v2
python -m experiments.evaluate_margin test data/v2/skillscope_data_v2.db data/v2
```

## From the demo to the final comparison

1. Use the fixed issue assignments in `data/v2/issue_splits.csv` for every model in the comparison.
2. Establish the comparison score with a split-first version of the organizer random forest. Fit TF-IDF and run MLSMOTE within training data only. Apply the fitted vocabulary to real validation and test issues. Use the same issue population and skill columns for every model. If oversampling is reduced or omitted for runtime, identify that version explicitly in the results.
3. Train a text classifier for each skill. First score it on validation with a common threshold. Compare it with a predictor that guesses skills from their training-set frequencies alone. To test whether training frequency helps, group skills by their training prevalence and tune a validation cutoff for each group. Compare this with a shared cutoff and with per-skill cutoffs. A group cutoff also gives rare skills a fallback when validation has too few positives.
4. Choose thresholds on validation to improve micro-F1 while meeting the baseline's micro-precision and micro-recall. Freeze the choices, then evaluate both models on the same real test issues. Report all three metrics even if the goal is only partially met.

## Earlier experiments

The original local scripts are under `experiments/`. They open `skillscope_data.db` in the process's current directory. To run them against v2, create an alias once inside the v2 data folder.

```sh
(cd data/v2 && ln -s skillscope_data_v2.db skillscope_data.db)
(cd data/v2 && python ../../experiments/eda.py)
```

- `eda.py` summarizes the label distribution. On v2 it reports 3,070 issues, 14.5 labels per issue on average, and 75 labels with no positives.
- `trivial.py` tries global and repository-specific frequency baselines. Its original two-way split evaluates several thresholds on the holdout. Use a validation split for threshold selection in the final experiment.
- `honest.py` fits TF-IDF on training text and compares random forest with logistic regression. It skips MLSMOTE and chooses its active label columns using the whole dataset. It is an exploratory comparison.
- `competition_baseline/main.py` holds the organizers' reference implementation. The organizer notes below describe their release and historical protocol.

# Tool Competition - Skill Classification

## Competition Overview

The 2027 competition consists of building and assessing multi‑label classifiers that predict, for each issue, the set of domains and sub‑domains representing the skills required to solve it.


## Dataset

We release a dataset mined from 7,245 merged pull requests across 11 popular Java repositories (57,206 source files; 59,644 methods; 13,097 classes) annotated with 217 skill labels composed by domain/sub‑domains You may find the dataset in a SQLite database, named `skillscope_data.db`, [here](https://huggingface.co/datasets/NLBSE/SkillCompetition). This dataset is an updated version of the one submitted in the original [SkillScope](#citing-relevant-work) paper.

### Ready-made Table
Inside the database you will find a table named `nlbse_tool_competition_data_by_issue` that joins each pull request’s textual and code‑context features with its canonical domain/sub‑domain labels per issue. There is also a view `vw_nlbse_tool_competition_data_by_file` that labels each filename/function associated with each issue. 

- The `nlbse_tool_competition_data_by_issue` table contains a column for each domain and subdomain with an integer count of the number of matching APIs found for that issue. A value greater than zero indicates that domain/subdomain is present in the issue.

- The `vw_nlbse_tool_competition_data_by_file` is present for convenience purposes only and will not be used in evaluation of the model.

### Additional Metadata/Input Data is Allowed
Your model is allowed to use input data that is outside what is given in the database. You may use additional GitHub APIs to fetch more metadata, or download relevant files in an issue for further analysis. However, you must not use any third-party classification engine or the outputs present in `skillscope_data.db` as direct inputs to the model. 

### Baselines
Your models will be compared against the SkillScope Random‑Forest + TF‑IDF baselines reported in the paper by evaluating the overall prediction metrics against the issue classifications as recorded in the `nlbse_tool_competition_data_by_issue` table. The models you create should return a multi-label classification encoded in an one-hot encoded vector. However, it is the metrics of your models which will be the subject to the evaluation instead of the specific model output. Random Forest Baseline is provided in the folder `competition_baseline` with README and requirements.txt.

### Goal
Train, tune and evaluate your models on the provided splits and improve at least one of precision, recall, or micro‑F1 while not decreasing the remaining metrics relative to the best baseline.

## Organizers

The skill classification competition is organized by: Fabio Santos (fabio.deabreusantos@colostate.edu), and Jacob Penney (jmp458@nau.edu)

## Submission Acceptance & Competition

Submissions will first be filtered to ensure they do not lower any of the three core metrics (precision, recall, micro‑F1) compared with the baseline. Among qualifying submissions, ranking is determined by the largest positive improvement in micro‑F1. Ties will be broken by (1) precision, then (2) runtime.

Submissions will be judged on:
- Clarity and completeness of the paper.
- Availability and reproducibility of code/tool (open‑source required).
- Correct reporting of metrics.
- Quality of documentation.

Accepted papers will appear in the **NLBSE ’27 proceedings**.

### Ranking Details

Participants submit a single multi‑label classifier. Rankings proceed in two stages:

1. Eligibility check: The submission must *not* reduce any of precision, recall, or micro‑F1 compared with the baseline.
2. Ordering: Qualifying submissions are ordered by the greatest positive ∆micro‑F1.

## Citing Relevant Work

### General Competition Citation:

```tex
@inproceedings{nlbse2027,
  author = {Mock, Moritz and Borsani, Thomas and Russo, Barbara and Santos, Fabio and and Penney, Jacob and Valenzuela{-}Toledo, Pablo and Kehrer, Timo and Panichella, Sebastiano },
  title={The NLBSE'27 Tool Competition and Challenge},
  booktitle={Proceedings of The 6th International Workshop on Natural Language-based Software Engineering (NLBSE'27)},
  year={2027}
}
```

### Skill Competition Citation:
```tex
@inproceedings{carter2025skillscope,
    title        = {SkillScope: A Tool to Predict Fine-Grained Skills Needed to Solve Issues on GitHub},
    author       = {Carter, Benjamin C. and Contreras, Jonathan Rivas and Llanes Villegas, Carlos A. and Acharya, Pawan and Utzerath, Jack and Farner, Adonijah O. and Jenkins, Hunter and Johnson, Dylan and Penney, Jacob and Steinmacher, Igor and Gerosa, Marco A. and Santos, Fabio},
    year         = 2025,
    booktitle    = {2025 IEEE/ACM International Workshop on Natural Language-Based Software Engineering (NLBSE)},
    volume       = {},
    number       = {},
    pages        = {9--12},
    doi          = {10.1109/NLBSE66842.2025.00007},
    keywords     = {Random Forest;Training;Java;Large language models;Semantics;Retrieval augmented generation;Machine learning;Open source software;Software engineering;Software development management;software engineering;skill categorization;open source software (OSS);machine learning;large language models}
}
```
```tex
@article{santos2023tag,
    title        = {Tag that issue: applying API-domain labels in issue tracking systems},
    author       = {Santos, Fabio and Vargovich, Joseph and Trinkenreich, Bianca and Santos, Italo and Penney, Jacob and Britto, Ricardo and Pimentel, Jo{\~a}o Felipe and Wiese, Igor and Steinmacher, Igor and Sarma, Anita and others},
    year         = 2023,
    journal      = {Empirical Software Engineering},
    publisher    = {Springer},
    volume       = 28,
    number       = 5,
    pages        = 116
}
```
```tex
@inproceedings{vargovich2023givemelabeledissues,
    title        = {Givemelabeledissues: An open source issue recommendation system},
    author       = {Vargovich, Joseph and Santos, Fabio and Penney, Jacob and Gerosa, Marco A and Steinmacher, Igor},
    year         = 2023,
    booktitle    = {2023 IEEE/ACM 20th International Conference on Mining Software Repositories (MSR)},
    pages        = {402--406},
    organization = {IEEE}
}
```
