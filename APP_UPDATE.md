# Improved model selector and interface

Run `python run_project.py --reuse-processed --results-dir results_temporal` to train and evaluate using the current feature modes. Then start the app with `streamlit run app.py -- --results-dir results_temporal`.

The app defaults to `results/` when no results directory is supplied. Retrain before using models from older experiments that depend on retired feature modes.

Select one of four algorithms; Logistic Regression is recommended by validation AP. Choose a captured example, upload a feature CSV, or enter values manually. The UI displays the active model's feature count, validation AP and threshold. With timestamps, historical models use prior contiguous windows; captured examples include up to 60 preceding windows. Timestamp-free inputs use the selected algorithm's separately trained static fallback. Use Predict traffic and download the output. The first normal/attack-labeled example is selected by the schedule, not by model correctness.

The four full-model Friday metrics in the comparison panel are retrospective follow-up results. Manual inputs use static models and may have lower performance. Scores are not calibrated probabilities, and the prototype is not a live security system.
