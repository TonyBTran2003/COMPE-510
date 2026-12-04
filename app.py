"""Interactive network intrusion application. Run: streamlit run app.py"""
import argparse
import hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
from config import DATA, RESULTS, FEATURES, MODEL_NAMES
from data_utils import load_intervals
from predict import load_summary, load_model, predict_table, select_input_model, captured_predictions

SHORT_NAMES = {'logistic': 'Logistic Regression', 'forest': 'Random Forest',
               'ada': 'AdaBoost', 'xgb': 'XGBoost'}
FEATURE_LABELS = {f: f.replace('_', ' ').capitalize() for f in FEATURES}
FEATURE_LABELS.update(tcp_count='TCP packets', udp_count='UDP packets',
                      syn_count='TCP SYN flags', ack_count='TCP ACK flags', rst_count='TCP RST flags',
                      unique_src_ips='Unique source IPs', unique_dst_ips='Unique destination IPs')



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA)
    parser.add_argument('--results-dir', type=Path, default=None)
    args = parser.parse_args()
    data_dir = args.data_dir
    # Prefer improved results when present, but never silently fall back after a broken run.
    improved = RESULTS.parent / 'results_improved'
    results_dir = args.results_dir if args.results_dir is not None else (improved if improved.exists() else RESULTS)
    st.set_page_config(page_title='Network Intrusion Detection', page_icon='🛡️', layout='wide')
    st.title('Network Intrusion Detection')
    st.caption('COMPE 510 • Classify five-second traffic intervals as normal or potential attack.')
    try:
        summary = load_summary(data_dir, results_dir)
        table = load_intervals(data_dir)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc)); st.stop()
    test = table.loc[table['split'] == 'test'].sort_values('window_start').reset_index(drop=True)
    recommendation = summary['app_model']
    st.subheader('1. Choose a model')
    names = list(MODEL_NAMES)
    name = st.selectbox('Machine learning model', names, index=names.index(recommendation),
                        format_func=lambda key: SHORT_NAMES[key] + (' — recommended' if key == recommendation else ''))
    try:
        bundle = load_model(data_dir, results_dir, name)
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc)); st.stop()
    st.caption(f"{bundle['display_name']} • Recommended model is selected by Thursday validation average precision.")
    with st.expander('Compare model performance'):
        try:
            metrics = pd.read_csv(results_dir / 'comparison' / 'metrics.csv')
            view = metrics.loc[metrics['split'] == 'test', ['model', 'average_precision', 'accuracy', 'precision', 'recall', 'f1', 'false_positive_rate']].copy()
            view['model'] = view['model'].map(SHORT_NAMES)
            for col in view.columns[1:]:
                view[col] = view[col].map(lambda v: f'{v:.1%}')
            st.dataframe(view.rename(columns={'model':'Model','average_precision':'Avg. precision','accuracy':'Accuracy','precision':'Precision','recall':'Recall','f1':'F1','false_positive_rate':'False-positive rate'}), hide_index=True, use_container_width=True)
            st.caption('Friday results are a follow-up comparison on a previously examined dataset. These are full model metrics, not manual-input fallback metrics.')
        except (FileNotFoundError, KeyError, ValueError):
            st.caption('Run evaluation to generate the comparison table.')
    st.divider()
    st.subheader('2. Provide network traffic')
    mode = st.radio('Input method', ['Captured example', 'Upload CSV', 'Manual input'], horizontal=True)
    example = test[['window_start', *FEATURES]].head(20)
    index = count = None
    if mode == 'Captured example':
        st.caption('Try the recorded Friday traffic. Actual labels are shown after prediction.')
        preset = st.selectbox('Quick example', ['First normal-labeled interval', 'First attack-labeled interval', 'Custom interval'])
        start = int(test.index[test.label == (1 if preset.startswith('First attack') else 0)][0]) if preset != 'Custom interval' else 0
        a, b = st.columns(2)
        index = int(a.number_input('Starting interval (row)', min_value=0, max_value=len(test)-1, value=start, step=1, key=f'row_{preset}'))
        count = int(b.number_input('Number of intervals', min_value=1, max_value=min(200, len(test)-index), value=1, step=1, key=f'count_{index}'))
        incoming = test.iloc[index:index+count][['window_start', *FEATURES]].copy()
        st.caption(f'{count} intervals • {count*5} seconds of traffic windows • starts {pd.to_datetime(incoming.window_start.iloc[0], unit="s", utc=True):%Y-%m-%d %H:%M:%S} UTC')
        with st.expander('View input statistics'):
            st.dataframe(incoming, hide_index=True, use_container_width=True)
    elif mode == 'Upload CSV':
        st.caption('Upload the 16 original feature columns. Include increasing five-second Unix timestamps in window_start to use traffic history; history starts at the first row and resets at gaps.')
        st.download_button('Download example CSV', example.to_csv(index=False), 'example_input.csv', 'text/csv')
        upload = st.file_uploader('Choose a processed traffic CSV', type=['csv'])
        if upload is None:
            st.stop()
        try:
            incoming = pd.read_csv(upload)
            if len(incoming) > 10000:
                raise ValueError('Upload at most 10,000 intervals.')
        except (ValueError, pd.errors.ParserError) as exc:
            st.error(f'Cannot read CSV: {exc}'); st.stop()
        with st.expander('Preview uploaded data'):
            st.dataframe(incoming.head(10), hide_index=True, use_container_width=True)
    else:
        st.caption('Enter one five-second interval. Defaults come from the first recorded normal-labeled interval.')
        values = {}
        for title, group in [('Packet size and volume', FEATURES[:6]), ('Protocols and addresses', FEATURES[6:13]), ('TCP flags', FEATURES[13:])]:
            with st.expander(title, expanded=(title == 'Packet size and volume')):
                cols = st.columns(3)
                for i, feature in enumerate(group):
                    values[feature] = cols[i % 3].number_input(FEATURE_LABELS[feature], min_value=0.0,
                        value=float(example.iloc[0][feature]), format='%.3f', key=f'manual_{feature}')
        incoming = pd.DataFrame([values])
    try:
        active = select_input_model(incoming, bundle)
    except ValueError as exc:
        st.error(str(exc)); st.stop()
    if active.get('using_static_fallback'):
        st.info('No timestamps: using the separately trained current-interval version of this model. Its performance and threshold differ from the historical model.')
    a, b, c = st.columns(3)
    a.metric('Validation AP', f"{active['validation_ap']:.1%}")
    b.metric('Model features', len(active.get('model_features', FEATURES)))
    c.metric('Decision threshold', f"{active['threshold']:.4f}")
    st.caption(f"Active feature mode: {active.get('feature_mode', 'raw')} • Attack scores are not calibrated probabilities.")
    # Keep download/results available across reruns; never show predictions for changed inputs.
    signature = (str(results_dir.resolve()), name, mode, index, count, bundle['dataset_id'],
                 (results_dir / 'models' / f'{name}.joblib').stat().st_mtime_ns,
                 hashlib.sha256(incoming.to_csv(index=False).encode()).hexdigest())
    st.subheader('3. Get predictions')
    if st.button('Predict traffic', type='primary', use_container_width=True):
        st.session_state.pop('prediction_result', None)
        try:
            with st.spinner('Classifying traffic…'):
                output = captured_predictions(test, index, count, bundle) if mode == 'Captured example' else predict_table(incoming, bundle)
                output['model'] = name
            st.session_state['prediction_result'] = (signature, output)
        except (ValueError, TypeError, KeyError) as exc:
            st.error(str(exc)); st.stop()
    saved = st.session_state.get('prediction_result')
    if saved is None or saved[0] != signature:
        st.caption('Click Predict traffic to see results for the current inputs.'); return
    output = saved[1]
    attacks = int(output.prediction.sum())
    a, b, c = st.columns(3)
    a.metric('Intervals analyzed', len(output)); b.metric('Potential attacks', attacks); c.metric('Predicted normal', len(output)-attacks)
    if len(output) == 1:
        score = float(output.attack_score.iloc[0])
        if attacks:
            st.warning('Prediction: Potential attack')
        else:
            st.success('Prediction: Normal traffic')
        st.metric('Attack score', f'{score:.4f}')
        st.caption(f"Score {'≥' if attacks else '<'} threshold {active['threshold']:.4f}")
    else:
        st.line_chart(pd.DataFrame({'Attack score': output.attack_score, 'Decision threshold': active['threshold']}))
    if 'scheduled_label' in output:
        st.caption('Scheduled label: 1 = overlaps a known attack period; 0 = otherwise. The schedule is not packet-level proof.')
    cols = [col for col in ['window_start', 'attack_score', 'prediction_label', 'scheduled_label'] if col in output]
    st.dataframe(output[cols], hide_index=True, use_container_width=True)
    st.download_button('Download predictions CSV', output.to_csv(index=False), f'{name}_predictions.csv', 'text/csv')
    st.caption('Educational prototype only. Potential attack flags require further investigation; normal predictions may miss attacks.')


if __name__ == '__main__':
    main()
