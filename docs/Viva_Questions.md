# Viva preparation

**1. Explain your project in one minute.**
It estimates the probability that a loan applicant will default. We trained on 1,000 past applicants, compared six algorithms, calibrated the best one and put it behind a Flask web app that shows the risk, a suggested action and the reasons.

**2. What is the target variable?**
Default (1) or repaid (0). 30% of records are defaults.

**3. Which algorithm did you choose and why?**
SVM with an RBF kernel: highest 5-fold cross-validation AUC (0.790). Random Forest was almost equal (0.789), so we do not claim SVM is clearly better.

**4. Your accuracy is only about 68%. Why?**
We lowered the cut-off to 0.27 to catch more defaulters: recall rose from 52% to 78%. At 0.50 accuracy is 78.5%. Predicting "repaid" for everyone gets 70% but catches no defaulter, so accuracy alone is a poor measure.

**5. What are precision and recall here?**
Recall: share of real defaulters we flagged (78%). Precision: share of flagged applicants who really defaulted (48%).

**6. What is ROC-AUC?**
The chance that the model ranks a random defaulter above a random good borrower. 0.5 is guessing, 1.0 is perfect. Ours is 0.808 on the test set.

**7. How did you handle class imbalance?**
Stratified splitting, class weights and a tuned threshold.

**8. What is one-hot encoding and scaling?**
One-hot turns each category into its own 0/1 column. Scaling puts numbers on a similar range, which SVM and KNN need.

**9. How did you avoid data leakage?**
Preprocessing is inside a pipeline fitted on training folds only. Model and threshold were chosen on training data; the test set was used for the final report.

**10. What is calibration?**
An SVM gives a score, not a probability. Sigmoid (Platt) calibration converts the score into a probability.

**11. How are the reasons calculated?**
Each field is replaced with a typical value and the change in probability is measured. It is approximate because fields are changed one at a time.

**12. Why did you remove gender and foreign-worker fields?**
Scoring people on them would be discriminatory. Other fields can still act as proxies, so a bias audit is needed.

**13. A surprising result: "no checking account" has low risk. Why?**
That is what this dataset shows. Possibly these applicants bank elsewhere, but the data cannot tell us. It is correlation, not cause.

**14. How is security handled?**
Hashed passwords, CSRF tokens on forms, parameterised SQL queries, input validation.

**15. What are the limitations?**
Small and old German data, not suitable for real lending in India without retraining and validation.
