# AI Error Auditing (Group 06)

Here are the errors we found in the code or the answers given by the AI (ChatGPT / Claude) during the project. For each one we say where it was, what was wrong, how we saw it and what we changed. Most of them are not "the code crashes" errors, the code was running fine, the problem was in the methodology. That's why they were not so easy to see.

At the end there is also one problem we found but did not fully fix, we prefer to say it.

---

## Flaw 1 - Amandine: `None` lab results turned into missing values

- **Context / File:** `01_eda_cleaning_preprocessing.ipynb`, section 2 (loading) and 3 (missing values)
- **AI output / issue:** the first code given by the AI was a simple `pd.read_csv(path, na_values="?")`. With the default settings pandas also reads the text `None` as NaN. Then the AI said that `max_glu_serum` and `A1Cresult` had more than 80 % missing values and proposed to drop them (or fill them with the mode).
- **How we detected it:** we did a `value_counts()` on `A1Cresult` and there was no `None` category at all, only `>8`, `Norm` and `>7`. But the UCI description says `None` means "not measured". So the missing values were created by us at loading, they were not in the file.
- **Fix applied:** `pd.read_csv(RAW_PATH, keep_default_na=False, na_values=["?"])`. Now `A1Cresult` has 82,506 `None` that we keep as a real category (renamed `NotMeasured` in `prepare_features`). The two columns are not in the missing values chart anymore. Not measuring the HbA1c is an information about the care of the patient, so dropping it would have been a mistake.

## Flaw 2 - Amandine: random split of stays (same patient in train and test)

- **Context / File:** `01_eda_cleaning_preprocessing.ipynb`, section 12
- **AI output / issue:** for the split the AI gave `train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)`. It works and the positive rate is the same in both sets, but the rows are hospital stays and not patients.
- **How we detected it:** 99,340 stays for only 69,987 patients, and one patient has 40 stays. We computed the intersection of `patient_nbr` between train and test with the AI split and it was not empty (6,755 patients in both sets). So the model could be tested on patients it already saw, and the scores would be too good.
- **Fix applied:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` with `groups=patient_nbr`, first fold = test. We added a check that prints the overlap (`Patients in both sets : 0`). The same grouping is used for all the CV folds of notebooks 02 and 03, and `patient_nbr` is removed from X.

## Flaw 3 - Felicia: preprocessing fitted before the cross-validation

- **Context / File:** `02_baseline.ipynb`, section 2 (comparison of the baselines)
- **AI output / issue:** the AI code did `X_enc = preprocessor.fit_transform(X_train)` once, and then `cross_validate(model, X_enc, y_train, cv=...)`. So the median imputation, the scaler and above all the one-hot encoder (with the rare category threshold at 0.5 %) were learned on all the training rows, including the validation part of each fold.
- **How we detected it:** when reading the code we saw that the `fit_transform` was outside the CV loop. It is exactly the example of the course (fitting a scaler before the split). The effect on the scores was small here, but it's still leakage and it would be worse with selection or target encoding.
- **Fix applied:** we created `make_pipeline(model)` = `Pipeline([("prep", build_preprocessor(...)), ("model", model)])` and we give the raw `X_train` to `cross_validate`. The preprocessor in `src/preprocessing.py` is returned unfitted on purpose. All the models of notebooks 02 and 03 use this function.

## Flaw 4 - Felicia: accuracy presented as a good result

- **Context / File:** `02_baseline.ipynb` and model screening of notebook 03 (Part I, section 4)
- **AI output / issue:** in the first summary of the results, the AI wrote that the logistic regression "performs well with 88.6 % accuracy" and proposed to use accuracy to rank the models. In the screening, KNN would have been the best model with this metric (accuracy 0.8862).
- **How we detected it:** 88.6 % is just the proportion of negative stays (11.4 % positives). The dummy model that always predicts "not readmitted" gets the same accuracy. And KNN has a recall of 0.0083, so it almost never detects a readmission.
- **Fix applied:** we added the `DummyClassifier` as a reference, we use average precision (PR-AUC) as main metric (random level = 0.114) and ROC-AUC as second one. Recall / precision / F1 are given but only to describe one threshold, not to rank the models. Accuracy is kept in the table only "for reference".

## Flaw 5 - Felicia: reference from the literature that we could not find

- **Context / File:** `02_baseline.ipynb`, section 2 (published reference)
- **AI output / issue:** we asked for state-of-the-art results on this dataset. The AI gave a paper with authors, year and an AUC around 0.78 for 30-day readmission. We could not find this paper on Google Scholar or PubMed with the title and the authors given.
- **How we detected it:** search on Google Scholar and PubMed, nothing matching. Also 0.78 was much higher than all our models and than the other papers we found, which was suspicious.
- **Fix applied:** we removed it and we only cite a paper we found and read ourselves: Emi-Johnson and Nkrumah (2025, PubMed 40385730), with ROC-AUC 0.642 for logistic regression and 0.667 for XGBoost. We also wrote that their split is stratified but not grouped by patient, so the numbers are not directly comparable with ours.

## Flaw 6 - Ambre: stacking and MLP with hidden leakage

- **Context / File:** `03_model_development-bis.ipynb`, Part II sections 3 and 4
- **AI output / issue (two related problems):**
  1. Stacking: the AI first proposed `StackingClassifier(..., cv=5)`. With an integer, sklearn makes inner folds without knowing the patients, so the meta-model is trained on predictions where the same patient can be in the inner train and the inner predicted part.
  2. MLP: before we asked for the wrapper, the first proposal was to oversample the positives on `X_train` with `RandomOverSampler` and then run `cross_validate` on the oversampled data. Copies of the same positive row then end up in training and validation folds.
- **How we detected it:** for 1, we read the sklearn doc of `StackingClassifier` (an int means `StratifiedKFold`, no groups). For 2, the recall and PR-AUC on validation were suspiciously high compared to all the other models, and the validation folds did not have 11.4 % positives anymore.
- **Fix applied:** class `PatientGroupKFold` that reads the patient id from the index of `X` and gives `StratifiedGroupKFold` splits to the stacking. For the MLP, the oversampling is done inside `BalancedMLP.fit`, so only the training part of each fold is changed, the validation keeps the real class balance. After the fix the MLP is at the level of the baseline (PR-AUC 0.2142), which is more realistic.

## Flaw 7 - Ambre: threshold chosen with the test set

- **Context / File:** `03_model_development-bis.ipynb`, Part I section 8 and Part II section 7
- **AI output / issue:** to find the best F1 threshold, the AI used `precision_recall_curve(y_test, model.predict_proba(X_test)[:, 1])` and then reported the F1 on the test set with this threshold.
- **How we detected it:** we had decided at the beginning that the test set is used only once, at the end. Choosing the threshold on the test and evaluating on it is optimistic, it is a form of tuning on the test.
- **Fix applied:** `oof_scores` computes out-of-fold predictions on the training set with `cross_val_predict` (patient-grouped folds), the threshold is chosen there, saved in `thresholds`, and then only applied to the test set in section 9. We also wrote in the notebook that even the OOF F1 is a bit optimistic because the threshold is chosen and evaluated on the same scores.

---

## Known issue not fully fixed

- **Early stopping split of the MLP (Ambre):** inside `BalancedMLP.fit`, the 10 % of rows kept for early stopping are taken with `train_test_split(..., stratify=y)`, so stratified but not grouped by patient. So a patient can be in the part used for training and in the part used to decide when to stop. This only changes the epoch where we stop, not the validation or test scores (those folds are still grouped), so we think the impact is small. We saw it late and did not have time to rerun everything. A clean version would pass the patient ids to `fit` and use `GroupShuffleSplit`.
- **No significance test between models:** the AI said several times that a model "outperforms" another with a difference of 0.003 in PR-AUC. We did not keep these sentences and we compare the differences with the std across folds instead, but we did not do a proper bootstrap by patient.
