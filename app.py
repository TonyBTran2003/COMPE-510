"""Interactive network intrusion application. Run: streamlit run app.py"""
import argparse
from pathlib import Path
import pandas as pd
import streamlit as st
from config import DATA, RESULTS, FEATURES
from data_utils import load_intervals
from predict import load_selected_model, predict_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    args = parser.parse_args()
    data_dir = args.data_dir
    results_dir = args.results_dir
    st.set_page_config(page_title="Network Intrusion Detection", page_icon="🛡️", layout="wide")
    st.title("Network Intrusion Detection")
    st.write("Classify five-second network traffic summaries as normal or attack.")
    try:
        bundle = load_selected_model(data_dir, results_dir)
        table = load_intervals(data_dir)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc)); st.stop()
    if bundle["synthetic"]:
        st.error("This application requires a model trained on the real dataset.")
        st.stop()
    st.caption(f"Model: {bundle['display_name']} | Validation AP: {bundle['validation_ap']:.3f} | Decision threshold: {bundle['threshold']:.3f}")
    st.write("The model uses 16 packet statistics. The attack score is a model score, not a calibrated probability or proof of an intrusion.")
    test = table.loc[table["split"] == "test"].reset_index(drop=True)
    example = test[FEATURES].head(20)
    st.download_button("Download example input CSV", example.to_csv(index=False), "example_input.csv", "text/csv")
    mode = st.radio("Input method", ["Choose captured example", "Upload feature CSV", "Enter features manually"])
    if mode == "Choose captured example":
        index = st.number_input("Friday interval row", min_value=0, max_value=len(test)-1, value=0, step=1)
        n = st.number_input("Number of consecutive intervals", min_value=1, max_value=min(200, len(test)-index), value=1, step=1, key=f"count_{index}")
        chosen = test.iloc[index:index+n]
        incoming = chosen[["window_start", *FEATURES]].copy()
        st.dataframe(incoming, hide_index=True)
        st.caption("Example labels are hidden until after prediction.")
    elif mode == "Upload feature CSV":
        st.caption("CSV must contain the same 16 feature names as the downloadable example. Additional columns are not used by the model.")
        uploaded = st.file_uploader("Upload processed traffic CSV", type=["csv"])
        if uploaded is None:
            st.stop()
        try:
            incoming = pd.read_csv(uploaded)
            if len(incoming) > 10000:
                raise ValueError("Upload at most 10,000 intervals per request.")
            st.dataframe(incoming.head(10), hide_index=True)
        except Exception as exc:
            st.error(f"Cannot read CSV: {exc}"); st.stop()
    else:
        st.caption("Enter statistics from one five-second interval. Start with the first captured example, then edit any value.")
        with st.form("manual"):
            columns = st.columns(4)
            values = {}
            for i, feature in enumerate(FEATURES):
                with columns[i % 4]:
                    values[feature] = st.number_input(feature, min_value=0.0, value=float(example.iloc[0][feature]), format="%.3f")
            submitted = st.form_submit_button("Predict")
        if not submitted:
            st.stop()
        incoming = pd.DataFrame([values])
    if mode != "Enter features manually" and not st.button("Predict", type="primary"):
        st.stop()
    try:
        output = predict_table(incoming, bundle)
    except (ValueError, TypeError) as exc:
        st.error(str(exc)); st.stop()
    attacks = int(output["prediction"].sum())
    a, b, c = st.columns(3)
    a.metric("Intervals", len(output)); b.metric("Flagged attacks", attacks); c.metric("Normal intervals", len(output)-attacks)
    if len(output) == 1:
        score = float(output["attack_score"].iloc[0])
        st.subheader(f"Prediction: {output['prediction_label'].iloc[0]}")
        st.metric("Attack score", f"{score:.3f}")
        st.progress(float(min(max(score, 0), 1)), text=f"Decision threshold: {bundle['threshold']:.3f}")
    else:
        st.line_chart(pd.DataFrame({"Attack score": output["attack_score"], "Threshold": bundle["threshold"]}))
    if mode == "Choose captured example":
        output["scheduled_label"] = chosen["label"].to_numpy()
        st.caption("Scheduled label: 1 = overlapping known attack interval; 0 = otherwise.")
    st.dataframe(output[[c for c in ["window_start", "attack_score", "prediction_label", "scheduled_label"] if c in output]], hide_index=True)
    st.download_button("Download predictions", output.to_csv(index=False), "predictions.csv", "text/csv")
    st.info("A score at or above the validation-selected threshold is flagged as attack. This is an educational prototype, not a live security system.")


if __name__ == "__main__":
    main()
