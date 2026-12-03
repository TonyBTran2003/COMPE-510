# 1–3 minute video demonstration guide

Before recording, ensure the real trained models and evaluation results exist, then run `streamlit run app.py -- --results-dir results_improved` (or use the directory of the chosen completed experiment). Prepare an example input CSV from the interface and identify a normal and an attack-labeled Friday interval (predictions can be incorrect; do not hide this). Check that the app is using the model selected on validation data.

Suggested sequence (about two minutes):

- 0:00–0:20: Explain the network security problem, dataset, and five-second classification.
- 0:20–0:45: Explain the four classifiers, including which were implemented by hand and which use libraries.
- 0:45–1:30: Open the app, select a captured interval, click Predict, show label, active feature mode and attack score/threshold; upload the example CSV and show the score plot and prediction table.
- 1:30–2:00: Show the real PR curve/comparison plot, state the actual test AP and baseline, explain one strength, weakness, and future improvement.

Record using any screen recorder, upload to a platform permitted by your course, and insert the actual instructor-accessible video URL in the final report. This file is a recording guide, not a recorded video.
