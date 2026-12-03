"""Validation/test evaluation in physical units using the shared contracts."""
import time
import numpy as np
import pandas as pd
from config import HERE, TrainingConfig, benchmark
from inference import LSTMPredictor
from utils.data_pipeline import prepare_dataset
from utils.metrics import evaluate_regression, evaluate_by_station, evaluate_acceptance, measure_execution
from utils.model_adapters import adapt_for_model
from utils.persistence import ExperimentRun
from utils.visualization import plot_training_history, plot_regression_evaluation, plot_station_errors
from utils.animations import animate_predictions, animate_residuals, animate_training_history, export_html

def predictions(predictor, partition, batch_size=256):
    records = []
    for batch in adapt_for_model(partition, 'lstm').iter_batches(batch_size):
        # CSV must retain the exact float32 prediction value as a float64 number;
        # short float32 formatting otherwise disagrees with saved double residuals.
        y = predictor.predict_scaled(batch.inputs, feature_names=predictor.feature_names).astype(np.float64)
        records.append(pd.DataFrame(dict(timestamp=batch.target_timestamps, station=batch.stations,
            actual=batch.original_targets, predicted=y, sample_id=batch.sample_ids)))
    frame = pd.concat(records, ignore_index=True)
    frame['dataset_id'] = predictor.manifest['dataset_id']; frame['model_id'] = 'lstm'
    frame['partition'] = partition.name; frame['target_unit'] = predictor.manifest['target_unit']
    frame['residual'] = frame.actual - frame.predicted
    frame['prediction_available'] = np.isfinite(frame.predicted)
    return frame

def evaluate(run_directory, *, evaluate_test=False, prepared=None):
    run = ExperimentRun(run_directory)
    if run.manifest['training_configuration']['smoke']:
        raise ValueError('Smoke checkpoints cannot be final benchmark models.')
    predictor = LSTMPredictor(run.directory)
    prepared = prepared or prepare_dataset(run.manifest['dataset_id'], config=predictor.fitted['config'])
    if prepared.metadata != predictor.fitted['metadata']:
        raise ValueError('Current benchmark preparation differs from training artifacts.')
    frames, evaluations, stations, timings = [], {}, {}, {}
    for name in ('validation','test') if evaluate_test else ('validation',):
        partition = getattr(prepared, name)
        start = time.perf_counter()
        frame = predictions(predictor, partition)
        elapsed = time.perf_counter() - start
        frames.append(frame)
        kw = dict(target_unit=prepared.target_unit, dataset_id=prepared.dataset_id, sample_ids=frame.sample_id)
        result = evaluate_regression(frame.actual, frame.predicted, **kw)
        result['acceptance'] = evaluate_acceptance(result)
        evaluations[name] = result
        if frame.station.notna().any():
            stations[name] = evaluate_by_station(frame.actual, frame.predicted, frame.station, **kw)
        first = adapt_for_model(partition, 'lstm').get_batch(range(min(256,len(partition))))
        timings[name] = dict(end_to_end_seconds=elapsed, amortized_sample_seconds=elapsed/len(frame), samples_per_second=len(frame)/elapsed,
            batch=measure_execution(lambda:predictor.predict_scaled(first.inputs, feature_names=predictor.feature_names),
                n_samples=len(first.inputs), batch_size=len(first.inputs), warmup=1, repeats=3),
            single=measure_execution(lambda:predictor.predict_scaled(first.inputs[:1], feature_names=predictor.feature_names),
                n_samples=1, batch_size=1, warmup=2, repeats=10),
            checkpoint_bytes=run.read_artifact('model_checkpoint').stat().st_size)
    # Separate evaluations permit validation-only inspection before the explicit final-test action.
    suffix = 'final' if evaluate_test else 'validation'
    folder = run.directory / f'evaluation_{suffix}'
    folder.mkdir(exist_ok=False)
    combined = pd.concat(frames, ignore_index=True)
    from utils.result_schema import validate_predictions
    validate_predictions(combined, run.manifest).to_csv(folder/'predictions.csv',index=False)
    for key,value in [('metrics',evaluations),('station_metrics',stations),('performance',timings)]:
        run.save_json(f'{suffix}_{key}',f'evaluation_{suffix}/{key}.json',value)
    run.register_artifact(f'{suffix}_predictions',f'evaluation_{suffix}/predictions.csv')
    # Shared primary artifacts use the selected final evaluation, if requested.
    if evaluate_test and 'metrics' not in run.manifest['artifact_paths']:
        run.save_metrics(evaluations); run.save_predictions(combined)
    history = pd.read_csv(run.read_artifact('history'))
    plot_training_history(history, folder/'training.png',dataset_id=prepared.dataset_id,model_id='lstm',
        early_stopping_epoch=int(history.epoch.iloc[-1]) if history.early_stopping.iloc[-1] else None)
    frame = frames[-1]
    plot_regression_evaluation(frame, folder/'regression_full.png')
    # Complete-sample metric calculations above; bound only chronological displays.
    station = next(iter(frame.station.dropna()), None)
    display = frame if station is None else frame.loc[frame.station.eq(station)]
    display = display.head(240).copy()
    plot_regression_evaluation(display, folder/'regression_display_first_240.png')
    if station is not None:
        plot_station_errors(frame,folder/'station_errors.png')
        for name,group in frame.groupby('station'):
            plot_regression_evaluation(group.head(240),folder/f'station_{name}_first_240.png')
    animations = {'predictions':animate_predictions(display,max_frames=24), 'residuals':animate_residuals(display,max_frames=24),
        'training':animate_training_history(history,dataset_id=prepared.dataset_id,model_id='lstm',max_frames=30)}
    for name,figure in animations.items():
        export_html(figure,folder/f'{name}.html',standalone=False)
    for file in folder.iterdir():
        if file.suffix in ('.png','.html','.js'):
            run.register_artifact(f'{suffix}_{file.stem}_{file.suffix[1:]}',file.relative_to(run.directory).as_posix())
    if evaluate_test and not (run.directory/'report.md').exists(): run.generate_report()
    return evaluations
