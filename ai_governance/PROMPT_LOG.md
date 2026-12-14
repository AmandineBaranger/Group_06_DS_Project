# Prompt Engineering Log (Group 06)

We used ChatGPT and Claude mostly to go faster on boilerplate code and to get a second opinion on some choices. We don't log every small syntax question here, only the prompts where a wrong answer could break the methodology (leakage, metric, split, tuning).

What we learned quite fast: when we just wrote "do the preprocessing" or "train some models", the AI gave code that runs but often fits things on the full data or uses accuracy. So for the important steps we started to write prompts with (1) the exact shape of the data, (2) what is forbidden, (3) what we want as output. The entries below are the main ones.

---

## Entry 1 - Amandine (notebook 01, loading and missing values)

- **Context / Goal:** first look at `diabetic_data.csv` and decide what to do with the missing values. We had read in the UCI description that missing values are coded with `?`, and that `None` in the lab columns means "test not done".
- **Constraints applied:**
  - gave the schema: 101,766 rows x 50 columns, list of columns with their type
  - said explicitly that `?` is the only missing code and that `None` must stay a category
  - no imputation that uses statistics before the split
  - ask for a justification per column, not a global rule
- **Prompt (copied from the chat):**

> I have a pandas dataframe of 101766 rows and 50 columns (UCI diabetes 130 US hospitals). Missing values are written "?" in the csv. In the columns max_glu_serum and A1Cresult the value "None" is NOT missing, it means the test was not done and I want to keep it as a category.
> 1. give me the read_csv call that only converts "?" to NaN
> 2. give me the % of missing per column
> 3. for each column with missing values propose keep / drop / fill with a constant, with one sentence of justification
> Do not use mean or median imputation here, the train/test split is not done yet and I don't want leakage. If a column needs a learned imputation just say "do it later in the pipeline".

- **Outcome:** the AI gave `keep_default_na=False, na_values=["?"]` which is what we kept. For the decisions we kept its proposal for `weight` (96.9 % missing, drop) and for `race` (fill "Unknown"). We did not follow it for `medical_specialty`: it said drop (49 % missing), we kept it with a "Missing" category because the specialty can be informative. We also dropped `payer_code` for a different reason than the AI (insurance, not medical info).

---

## Entry 2 - Amandine (notebook 01, train/test split)

- **Context / Goal:** build the train/test split. We saw in the data that there are 99,340 stays but only 69,987 different patients, so some patients come back several times.
- **Constraints applied:**
  - one patient must be in only one set (no overlap)
  - keep the same positive rate (about 11.4 %) on both sides
  - reproducible (seed 42)
  - add a check in the code that proves there is no overlap
- **Prompt:**

> I need a train/test split 80/20 for a binary classification (target = readmitted <30 days, positive rate 11.4%). Rows are hospital stays, column patient_nbr is the patient id and one patient can have up to 40 stays. Constraints:
> - all the stays of a patient must be in the same set
> - stratified on the target as much as possible
> - random_state=42
> - after the split print the number of patients that are in both sets (must be 0) and the positive rate in each set
> Don't use train_test_split with stratify only, it does not handle the groups.

- **Outcome:** the AI proposed `GroupShuffleSplit` first, which does not stratify. We asked again and used `StratifiedGroupKFold(n_splits=5)` and took the first fold as test. Result: 79,473 / 19,867 stays, 0 patients in common, 11.39 % positives on both sides. We saved the split in `data/processed/` so the other notebooks use exactly the same one.

---

## Entry 3 - Felicia (notebook 02, baseline and metric choice)

- **Context / Goal:** choose and evaluate the baseline models, and choose the metric.
- **Constraints applied:**
  - class imbalance given in the prompt (about 8 negatives for 1 positive)
  - cross-validation grouped by patient, preprocessing inside the pipeline
  - asked for a dummy model so we have the "no information" level
  - asked to explain which metric to use and why accuracy is not ok
- **Prompt:**

> Context: X_train has 79473 rows (raw features, not encoded), y_train is binary with 11.4% positives, groups_train = patient id. I already have a function build_preprocessor(num_cols, cat_cols) that returns an UNFITTED ColumnTransformer.
> Write a cross-validation that compares: DummyClassifier (most_frequent), LogisticRegression, LogisticRegression(class_weight="balanced"), DecisionTreeClassifier(max_depth small, balanced).
> Rules: use StratifiedGroupKFold(5, shuffle=True, random_state=42) with groups=groups_train. The preprocessor must be inside a Pipeline so it is fitted on the training fold only. Report train and validation scores for average precision, ROC-AUC, recall, precision, f1. Do not report accuracy as the main metric. Also tell me what AP a random model would get.

- **Outcome:** code mostly kept. The AI answer said that the AP of a random model equals the positive rate (0.114), which we checked with the dummy model (0.1139). We chose the balanced logistic regression as baseline: almost the same AP as the normal one (0.2110 vs 0.2113) but recall at 0.5 goes from 0.017 to 0.542.

---

## Entry 4 - Felicia (notebook 03, evaluation setup and model screening)

- **Context / Goal:** start notebook 03 with a fair comparison of many standard models.
- **Constraints applied:**
  - same folds for every model
  - every model wrapped in `make_pipeline`
  - class weights when the model accepts them
  - table sorted by PR-AUC, with the std across folds so we can see if differences are just noise
- **Prompt:**

> I want to compare 8 sklearn classifiers on the same 5 folds (StratifiedGroupKFold grouped by patient, seed 42): logistic regression, ridge classifier, LinearSVC, decision tree, random forest, extra trees, HistGradientBoosting, KNN. Each one must be in Pipeline([("prep", build_preprocessor(...)), ("model", ...)]). Use class_weight="balanced" when possible. Write a function evaluate_cv(model, name, cv) that returns mean and std of roc_auc, average_precision, recall, precision, f1, accuracy and fit time. Put error_score="raise" so I see real errors. Sort by average precision. LinearSVC and Ridge have no predict_proba, check that the scorers still work.

- **Outcome:** we kept the `evaluate_cv` structure. HistGradientBoosting was first (PR-AUC 0.2218) but the 5 best models were within about 0.013, which is close to the fold std (about 0.011), so we did not over-interpret the ranking. KNN has the best accuracy (0.886) and almost zero recall, which confirmed that accuracy is useless here.

---

## Entry 5 - Ambre (notebook 03 Part I, hyperparameter tuning without optimism)

- **Context / Goal:** tune the finalists and compare them fairly with the baseline.
- **Constraints applied:**
  - search space given by us (log scale for `C` and `learning_rate`)
  - scoring = average precision, same patient-grouped folds
  - parameters prefixed `model__` because of the pipeline
  - asked how to avoid reporting an optimistic score from the search
- **Prompt:**

> I have 4 pipelines (prep + model) to tune: HistGradientBoosting, RandomForest, LogisticRegression, LinearSVC, all balanced. Use RandomizedSearchCV, n_iter=30, scoring="average_precision", cv = my StratifiedGroupKFold and pass groups=groups_train to fit. Here are my search spaces: [spaces pasted]. The params must be prefixed with model__.
> Important: best_score_ is chosen on the same folds so it is biased. Propose a way to re-evaluate the tuned models and the baseline on other folds, without touching the test set.

- **Outcome:** we added a second splitter `cv_eval` (seed 43) and re-evaluated every tuned model and the baseline on it. The tuned HGB gets PR-AUC 0.2241 vs 0.2103 for the baseline. The difference between search score and new folds was below 0.001, so the tuning was not very optimistic, but it was good to check.

---

## Entry 6 - Ambre (notebook 03 Part II, stacking and neural network)

- **Context / Goal:** go beyond the standard models with ensembles and an MLP, without adding new leakage.
- **Constraints applied:**
  - the inner CV of the stacking must also be grouped by patient
  - oversampling for the MLP only on the training part of each fold, never on validation
  - early stopping on PR-AUC, not on the loss
  - the model must keep the sklearn interface (`fit`, `predict_proba`) so it works with `cross_validate` and `RandomizedSearchCV`
- **Prompt:**

> I want a StackingClassifier with 3 tuned pipelines (HGB, RF, LogReg) and a balanced LogisticRegression as final estimator. Problem: StackingClassifier makes its own inner cv and it does not know the patients, so the same patient can be in the inner train and the inner predicted part. My X_train is a dataframe with its index kept, and groups_train is a Series with the same index. Write a small cv class that reads the patient ids from X.index and returns StratifiedGroupKFold splits.
> Second thing: write a wrapper around MLPClassifier (sklearn, BaseEstimator + ClassifierMixin) that oversamples the positive class INSIDE fit only, does early stopping on average precision with patience 5 and restores the best weights. Do not oversample before cross_validate.

- **Outcome:** this gave the base of `PatientGroupKFold` and `BalancedMLP`. We had to fix some things ourselves (see AI_AUDIT, flaw 6). Results: stacking ROC-AUC 0.6719 / PR-AUC 0.2231, MLP tuned 0.6637 / 0.2142, so not better than the tuned HGB alone, and much slower for the stacking (about 110 s).
