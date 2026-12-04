# Improved model selector and interface

Copy `app.py` and `predict.py` into the project root and `tests/test_model_selection.py` into the existing `tests/` directory. Keep the existing `data/`, `results/`, `results_improved/`, `.venv/`, and `.git/` folders. No retraining or PCAP extraction required.

Run `python -m unittest discover -s tests -v` (15 tests), then `streamlit run app.py -- --results-dir results_improved`.

The application also prefers `results_improved/` automatically if it exists. Use `--results-dir results` to explicitly request original artifacts; compatibility with older pickled models is not guaranteed after changes to the model classes. The improved models are the intended artifacts.

Select one of four algorithms; Logistic Regression is recommended by validation AP. Choose a captured example, upload a feature CSV, or enter values manually. The UI displays the active model's feature count, validation AP and threshold. With timestamps, historical models use prior contiguous windows; captured examples include up to 60 preceding windows. Timestamp-free inputs use the selected algorithm's separately trained static fallback. Use Predict traffic and download the output. The first normal/attack-labeled example is selected by the schedule, not by model correctness.

The four full-model Friday metrics in the comparison panel are retrospective follow-up results. Manual inputs use static models and may have lower performance. Scores are not calibrated probabilities, and the prototype is not a live security system.
