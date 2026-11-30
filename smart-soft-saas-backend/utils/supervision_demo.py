"""Synthetic fault/estimate replay, never real sensor-failure performance."""

from dataclasses import asdict
import json
import pandas as pd
from .config import DATASETS_DIR
from .demo_data import synthetic_predictions
from .fault_simulation import inject_fault
from .supervision import SensorSupervisor, SupervisionConfig, calibrate_residual_reference, evaluate_fault_events
from .visualization import _plt, _save
from .animations import animate_supervision, export_html, export_preview


def generate_supervision_demo():
    output=DATASETS_DIR/'reports'/'supervision_demo'; output.mkdir(parents=True,exist_ok=True)
    source=synthetic_predictions(n=120)
    source.loc[source.index[:24],'partition']='train'
    reference=calibrate_residual_reference(source.residual.iloc[:24],partition='train')
    config=SupervisionConfig(reference_mean=reference['reference_mean'],reference_std=reference['reference_std'],reference_scope='train',
        cusum_k=.5,cusum_h=5,residual_threshold=1,spike_threshold=4,frozen_observations=4,drift_threshold_per_hour=.3,
        warmup_observations=3,persistence_observations=2,recovery_observations=3)
    metrics={}; annotated=None
    for kind in ('spike','offset','drift','frozen','missing','disconnection'):
        injection=inject_fault(source,column='actual',fault_type=kind,start='2024-01-02 06:00',duration_hours=12,magnitude=5,station='A')
        data=injection.modified.copy(); data['residual']=data.actual-data.predicted
        supervisor=SensorSupervisor(config)
        records=[supervisor.update(timestamp=row.timestamp,station='A',measured_value=row.actual,predicted_value=row.predicted,inputs_available=True,measurement_received=bool(injection.measurement_received.loc[index])) for index,row in data.iterrows()]
        states=pd.DataFrame(records)
        metrics[kind]={'synthetic_ground_truth_only':True,'event':injection.event,
            'evaluation':evaluate_fault_events(data.timestamp,injection.fault_mask,states.alarm,output_available=states.output_available,soft_sensor_available=states.estimate_available)}
        plt=_plt(); fig,axes=plt.subplots(3,1,figsize=(14,9),layout='constrained',sharex=True)
        axes[0].plot(data.timestamp,source.actual,label='Original synthetic signal'); axes[0].plot(data.timestamp,data.actual,label='Fault-injected physical signal'); axes[0].plot(data.timestamp,data.predicted,label='Synthetic estimate (not trained)')
        axes[0].set_ylabel('Synthetic units'); axes[0].legend(fontsize=8)
        axes[1].plot(data.timestamp,states.cusum_positive,label='CUSUM +'); axes[1].plot(data.timestamp,states.cusum_negative,label='CUSUM -'); axes[1].axhline(config.cusum_h,ls='--',label='Illustrative configured h'); axes[1].legend(fontsize=8); axes[1].set_ylabel('Standardized cumulative sum')
        status_codes={name:i for i,name in enumerate(('WARMING_UP','NORMAL','SUSPECT','FAULT','RECOVERING','UNAVAILABLE'))}
        axes[2].step(data.timestamp,states.sensor_status.map(status_codes),where='post',label='Causal status')
        axes[2].axvspan(pd.Timestamp(injection.event['start']),pd.Timestamp(injection.event['end_exclusive']),color='crimson',alpha=.12,label='Injected ground-truth interval')
        axes[2].set_yticks(list(status_codes.values()),list(status_codes)); axes[2].legend(fontsize=8); axes[2].set_xlabel('Timestamp'); axes[2].tick_params(axis='x',rotation=20)
        fig.suptitle(f'SYNTHETIC {kind}: illustrative settings, not calibrated SmartSoft failure performance')
        _save(fig,output/f'synthetic_{kind}.png')
        if kind=='offset':
            annotated=data.copy()
            for column in ('sensor_status','output_available','output_source','inputs_available','estimate_available'):
                annotated[column]=states[column].to_numpy()
            annotated['anomaly_flag']=states.alarm.to_numpy(); annotated['fault_mask']=injection.fault_mask
    figure=animate_supervision(annotated,station='A',start='2024-01-02',end='2024-01-03 12:00',max_frames=36)
    export_html(figure,output/'synthetic_supervision.html',standalone=False)
    export_preview(figure,output/'synthetic_supervision_preview.png')
    (output/'synthetic_event_evaluation.json').write_text(json.dumps({'synthetic_only':True,'thresholds_not_scientifically_validated':True,'configuration':asdict(config),'calibration':reference,'faults':metrics},indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (output/'README.md').write_text('# SYNTHETIC supervision demonstrations\n\nSignals and estimates are synthetic fixtures. No model is trained. CUSUM mean/std use a designated synthetic training reference; k/h and other settings are illustrative, not validated thresholds. Statistical alarms create SUSPECT status only. Physical values are not automatically corrected; FAULT requires explicit external confirmation. Missing/confirmed-fault targets can use soft estimates only when independent inputs and estimates are valid. No real-data fault metrics are claimed. Recovery delay describes alarm clearance, not independently verified sensor repair.\n',encoding='utf-8')
    return output


if __name__=='__main__': print(generate_supervision_demo())
