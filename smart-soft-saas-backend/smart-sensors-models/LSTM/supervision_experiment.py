"""Validation-only controlled faults with genuine trained LSTM estimates."""
from dataclasses import asdict
import numpy as np
import pandas as pd
from config import benchmark
from inference import LSTMPredictor
from evaluate import predictions
from utils.data_pipeline import prepare_dataset
from utils.persistence import ExperimentRun
from utils.supervision import SensorSupervisor, SupervisionConfig, calibrate_residual_reference, evaluate_fault_events, check_input_health
from utils.fault_simulation import inject_fault
from utils.animations import animate_supervision, export_html
from utils.visualization import _plt, _save

def supervise(run_directory):
    run = ExperimentRun(run_directory)
    if run.manifest['training_configuration']['smoke']: raise ValueError('Use a full benchmark checkpoint.')
    predictor = LSTMPredictor(run.directory)
    prepared = prepare_dataset(run.manifest['dataset_id'], config=benchmark())
    train = predictions(predictor,prepared.train)
    validation = predictions(predictor,prepared.validation)
    validation['benchmark_position'] = np.arange(len(validation))
    reference = calibrate_residual_reference(train.residual.to_numpy(),partition='train')
    # Threshold is an explicitly recorded validation quantile, not a scientific acceptance criterion.
    threshold = float(validation.residual.abs().quantile(.99))
    config = SupervisionConfig(reference_mean=reference['reference_mean'],reference_std=reference['reference_std'],reference_scope='train',
        cusum_k=.5,cusum_h=5,residual_threshold=threshold,spike_threshold=max(threshold,1e-6),frozen_observations=4)
    station = next(iter(validation.station.dropna()),None)
    source = validation if station is None else validation.loc[validation.station.eq(station)]
    # Select a single uninterrupted interval to prevent misleading delay measurements.
    segments = source.timestamp.diff().ne(pd.Timedelta(hours=1)).cumsum()
    group = max((g for _,g in source.groupby(segments)),key=len)
    source = group.head(240).reset_index(drop=True)
    if len(source)<18: raise ValueError('Need at least 18 uninterrupted validation endpoints.')
    fault_start = max(4, min(30,len(source)//4))
    fault_duration = min(12,max(2,len(source)//4))
    raw = prepared.validation.preprocessing
    keys = ['station','timestamp'] if 'station' in raw.data else ['timestamp']
    original_mask = raw.missing_mask.loc[raw.data.sort_values(keys).index].to_numpy()
    health = []
    for position in source.benchmark_position:
        sample = prepared.validation.sequences[int(position)]
        health.append(check_input_health(sample.inputs,
            original_missing_mask=original_mask[sample.start_index:sample.end_index+1])['inputs_available'])
    source['independent_inputs_healthy'] = health
    destination = run.directory/'supervision'; destination.mkdir(exist_ok=False)
    results = {}
    for kind in ('spike','offset','drift','frozen','missing','disconnection'):
        injection = inject_fault(source,column='actual',fault_type=kind,start=source.timestamp.iloc[fault_start],duration_hours=fault_duration,
            magnitude=5*reference['reference_std'],station=station)
        data = injection.modified.copy(); data['residual']=data.actual-data.predicted
        monitor = SensorSupervisor(config)
        records=[]
        for index,row in data.iterrows():
            # A finite benchmark window may contain bounded-filled measurements;
            # original missing masks independently veto deployment fallback.
            records.append(monitor.update(timestamp=row.timestamp,station=station or 'single_series',measured_value=row.actual,
                predicted_value=row.predicted,inputs_available=bool(row.independent_inputs_healthy),measurement_received=bool(injection.measurement_received.loc[index])))
        states = pd.DataFrame(records)
        results[kind]=dict(event=injection.event,evaluation=evaluate_fault_events(data.timestamp,injection.fault_mask,states.alarm,
            output_available=states.output_available,soft_sensor_available=states.estimate_available))
        for column in states:
            if column not in data: data[column]=states[column].to_numpy()
        data['raw_model_prediction'] = data.predicted
        data['predicted'] = data.predicted.where(states.estimate_available.to_numpy())
        data['prediction_available'] = np.isfinite(data.predicted)
        data['residual'] = data.actual-data.predicted
        data['reference']=source.actual; data['fault_mask']=injection.fault_mask; data['anomaly_flag']=states.alarm
        data.to_csv(destination/f'{kind}.csv',index=False)
        plt=_plt(); fig,axes=plt.subplots(3,1,figsize=(12,9),sharex=True,layout='constrained')
        axes[0].plot(data.timestamp,source.actual,label='Original validation reference')
        axes[0].plot(data.timestamp,data.actual,label='Simulated physical measurement')
        axes[0].plot(data.timestamp,data.predicted,label='Trained LSTM estimate'); axes[0].legend(fontsize=7)
        axes[0].set_ylabel(prepared.target_unit)
        axes[1].plot(data.timestamp,states.cusum_positive,label='CUSUM +'); axes[1].plot(data.timestamp,states.cusum_negative,label='CUSUM -'); axes[1].legend()
        axes[2].step(data.timestamp,states.alarm.astype(int),label='Statistical alarm')
        axes[2].step(data.timestamp,injection.fault_mask.astype(int),label='Injected fault'); axes[2].legend()
        fig.suptitle(f'{prepared.dataset_id}: simulated {kind}; illustrative CUSUM k=.5, h=5')
        _save(fig,destination/f'{kind}.png')
        # Start animation at the actual fault interval.
        export_html(animate_supervision(data.iloc[max(0,fault_start-10):fault_start+fault_duration+20],max_frames=60),destination/f'{kind}.html',standalone=False)
    unavailable = SensorSupervisor(config).update(timestamp=source.timestamp.iloc[0],station=station or 'single_series',
        measured_value=None,predicted_value=source.predicted.iloc[0],inputs_available=False,measurement_received=False)
    run.save_json('supervision_results','supervision/results.json',dict(simulated_faults_only=True,configuration=asdict(config),
        calibration=reference,interval_observations=len(source),fault_duration_hours=fault_duration,
        residual_threshold_method='99th percentile absolute validation residual',cusum_settings='Illustrative; not validated sensor-failure thresholds',
        independent_input_failure=unavailable,faults=results))
    for file in destination.iterdir():
        if file.name!='results.json': run.register_artifact(f'supervision_{file.stem}_{file.suffix[1:]}',file.relative_to(run.directory).as_posix())
    return results
