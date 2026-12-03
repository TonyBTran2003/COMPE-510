# Final report checklist (5–7 pages, single column, 1-inch margins, 11-point font)

This is a writing guide, not a completed report. Run the **real** pipeline first. Use new figures and measurements, never demo or original seven-model results.

1. **Introduction (5 points):** Network intrusion detection and its engineering importance; five-second binary classification problem.
2. **Related Work (7):** Read and verify at least two papers; adapt `Related_Work/Related_Work.md` and discuss differences in observation unit, labels, features and day splits.
3. **Problem Formulation (10):** Given packet-header records and scheduled attack intervals, predict 0/1 for each 5-second window. Define x(t), y(t), input/goal/constraints, AP baseline and stretch goal. Explain that scheduled labels are interval-level, not per-packet truth.
4. **Methods (10):** Explain the original 16 features, derived ratios, log transforms and past-window means, labeling, class weighting, training-only logistic scaling, handwritten gradient descent and Gini-based forest, library AdaBoost and XGBoost. Explain the staged validation search, selected feature modes and weighting, and the threshold policy/recall constraint. The course classification (in-class: logistic/forest; outside-class: Ada/XGB) follows your stated instructions.
5. **Data Description and Experimental Setup (10):** Cite dataset source. Use `results/eda/dataset_summary.json`, `daily_summary.csv`, `feature_statistics.csv`, `environment.json`, EDA plots, and `results/models/*.json`. Report actual packet counts, sizes/ratio, class distributions, selected settings, hardware, and splits. Describe the exploratory analysis and machine learning plan. Supply raw and processed data according to the instructor's delivery instructions.
6. **Experimental Results and Analyses (20):** Use `results/comparison/metrics.csv`, PR curves, comparison plot and confusion matrices. Compare all four models against the no-skill AP reference. Explain precision/recall tradeoffs, thresholding, under/overfitting and possible dataset shift. Discuss strengths/weaknesses: logistic is simple and interpretable but linear; forest models nonlinear interactions but is more expensive; AdaBoost can be sensitive to noise; XGBoost is flexible but needs tuning. Discuss whether the selected model exceeds random baseline and 0.80 AP using actual results. Note the limits of aggregate labels, inherited schedule, prior inspection of the dataset week, fixed day split, staged tuning grid, and the previously inspected Friday split. Avoid inventing explanations unsupported by observed evidence.
7. **Application and User Interaction (10):** Explain Streamlit input modes, feature schema, selected model, threshold, score and output plot. Include a real screenshot. AI assistance disclosure example (edit to reflect actual work): “We used ChatGPT to assist with simplifying the existing code, generating handwritten model implementations, building the Streamlit interface, and writing tests and documentation. We reviewed the implementation, verified the inputs and outputs, and evaluated it on our dataset [include only work you actually completed].” Follow any additional course AI policy.
8. **Conclusion (3):** Summarize the project and actual results. Future work: externally validated data, improved labels, richer historical features, calibration, larger tuning grids, and real-time testing.
9. **Video Demo (10):** Insert your actual public or instructor-accessible 1–3 minute video link. See `Video_Demonstration/README.md`.
10. **References:** Cite both verified papers and dataset source.
11. **Individual Contributions (mandatory):** Specify each member's actual contributions. The original proposal assigned Tony statistical operations/feature engineering, Logistic Regression and AdaBoost; Jacobo packet import/preprocessing, Random Forest and XGBoost; both tuning/results/plots. For the required outside-class models, the planned division is Tony — AdaBoost, Jacobo — XGBoost. These are proposed roles, not independently verified authorship. Update the section to accurately describe the revised implementation, review, AI assistance and testing done by each person. Each member must actually implement/contribute their assigned outside-class algorithm as required by the instructor.

## Final presentation outline (10 slides, 7–8 minutes)

1. Title and team
2. Engineering problem and motivation
3. Dataset and exploratory analysis
4. Five-second preprocessing and features
5. Chronological split and tuning
6. Handwritten Logistic Regression and Random Forest
7. Library AdaBoost and XGBoost
8. Real model results and comparison
9. Application demonstration
10. Conclusion and limitations

## Final ZIP

Include code, completed report, original proposal slides (included here as PDF), completed 7–10 slide final presentation. Add the generated real processed dataset and follow your instructor's raw dataset submission instructions (the large captures were not provided here). Keep the video link in the report. This revision alone is not the final submission.
