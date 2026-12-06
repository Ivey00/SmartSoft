"""Production causal inference, live watchdog, offline replay and shared supervision."""
from collections import deque
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
from utils.supervision import SensorSupervisor,SupervisionConfig,check_input_health
from .pipeline import ARTIFACTS,CANDIDATE_FEATURES,SEQUENCE,load_bundle,infer_bundle,engineer_frame,load_data
from app_environment import require_local_hardware, project_path
from utils.config import PROJECT_ROOT, ASSET_ROOT


class ThermalRuntime:
    def __init__(self,bundle=None,deployment=None,model=None):
        self.deployment=deployment or json.loads((ARTIFACTS/'deployment.json').read_text())
        if model is not None:
            if model not in self.deployment['runs']:raise ValueError('Unknown thermal model')
            # Preserve the recorded validation recommendation; selection is a runtime override.
            if model != self.deployment['recommended']:
                from utils.persistence import ExperimentRun
                run=ExperimentRun(project_path(self.deployment['runs'][model],ASSET_ROOT))
                predictions=pd.read_csv(run.read_artifact('thermal_predictions'))
                validation=predictions[predictions.partition.eq('validation')]
                residual=(validation.actual-validation.predicted).dropna().to_numpy()
                if not len(residual) or not np.isfinite(residual).all():raise ValueError('Validation residual calibration unavailable')
                cfg=self.deployment['supervision']|{'residual_threshold':max(2.,float(np.quantile(np.abs(residual),.995)))}
                self.deployment=self.deployment|{'supervision':cfg}
        self.bundle=bundle or (load_bundle(self.deployment['runs'][model]) if model is not None else load_bundle())
        self.prep=self.bundle['preparation']
        self.buffer=deque(maxlen=self.prep['history']+SEQUENCE+2)
        self.supervisor=SensorSupervisor(SupervisionConfig(**self.deployment['supervision']))
        self.virtual=False;self.recovery=0;self.last=None

    def update(self,row,prediction_override=None):
        stamp=pd.Timestamp(row['timestamp'])
        if self.last is not None and stamp<=self.last:raise ValueError('Runtime timestamps must increase')
        if self.last is not None and abs((stamp-self.last).total_seconds()-2)>1:self.buffer.clear()
        self.last=stamp
        inputs={f:row.get(f,np.nan) for f in CANDIDATE_FEATURES}
        health=check_input_health(inputs,CANDIDATE_FEATURES)
        physical=row.get('temperature_c')
        valid=row.get('sensor_status','VALID')=='VALID' and physical is not None and np.isfinite(physical)
        self.buffer.append({'timestamp':stamp,**inputs,'temperature_c':np.nan})
        estimate=prediction_override;prediction_status='AVAILABLE' if estimate is not None else 'WARMING_UP'
        if estimate is None and health['inputs_available'] and len(self.buffer)>=self.prep['history']+SEQUENCE:
            frame=pd.DataFrame(self.buffer)
            engineered,names=engineer_frame(frame,self.prep['history'])
            context=engineered[names].iloc[-SEQUENCE:].to_numpy()
            if np.isfinite(context).all():
                x=self.prep['scaler'].transform(pd.DataFrame(context,columns=names))[None,:,:].astype('float32')
                estimate=float(infer_bundle(self.bundle,x)[0]);prediction_status='AVAILABLE'
            else:prediction_status='DEGRADED_INPUT_HISTORY'
        if not health['inputs_available']:
            estimate=None;prediction_status='UNAVAILABLE_HARDWARE'
        if estimate is not None and not np.isfinite(estimate):estimate=None;prediction_status='INVALID_ESTIMATE'
        received=bool(row.get('mqtt_connected',True)) and row.get('sensor_status') not in ('DISCONNECTED','STALE','DUPLICATE','MISSING')
        result=self.supervisor.update(timestamp=stamp,measured_value=float(physical) if valid else None,
             predicted_value=estimate,inputs_available=health['inputs_available'],measurement_received=received)
        # Explicit precautionary replacement policy; a statistical alarm is not confirmed sensor failure.
        if result['alarm'] or not valid:self.virtual=True;self.recovery=0
        elif self.virtual and estimate is not None and abs(float(physical)-estimate)<=self.deployment['supervision']['residual_threshold']:
            self.recovery+=1
            if self.recovery>=3:self.virtual=False;self.recovery=0
        elif self.virtual:self.recovery=0
        output=estimate if self.virtual else float(physical) if valid else None
        source='estimated' if self.virtual and estimate is not None else 'physical' if not self.virtual and valid else 'unavailable'
        candidate=result['fault_type']
        detected='disconnection' if not received and not row.get('mqtt_connected',True) else 'missing' if not valid else 'frozen_candidate' if 'possible_frozen_measurement' in candidate else 'spike_or_step_candidate' if 'spike_or_step_candidate' in candidate else 'residual_fault_candidate' if result['alarm'] else None
        return {'timestamp':stamp.isoformat(),'physical_temperature_c':float(physical) if valid else None,
            'estimated_temperature_c':estimate,'output_temperature_c':output,'operating_mode':source,
            'prediction_status':prediction_status,'sensor_status':result['sensor_status'],
            'acquisition_sensor_status':row.get('sensor_status'),'detected_fault_type':detected,
            'fault_evidence':candidate,'alarm':result['alarm'],'confirmed_fault':False,
            'humidity_pct':row.get('humidity_pct') if pd.notna(row.get('humidity_pct')) else None,
            'hardware':{f:float(v) if v is not None and np.isfinite(v) else None for f,v in inputs.items()},
            'mqtt_connected':bool(row.get('mqtt_connected',False)),'hardware_status':row.get('hardware_status'),
            'active_model':self.bundle['family'],'recovery_good_observations':self.recovery,
            'policy':'Physical primary; persistent shared-supervisor alarm/missing target selects estimate, three healthy residuals restore physical. Candidate alarms are not confirmed failures.'}


def replay(frame=None,limit=None,dropout=False,model=None):
    frame=load_data()[0] if frame is None else frame.copy()
    if limit is not None:frame=frame.tail(int(limit))
    runtime=ThermalRuntime(model=model);records=[]
    from utils.time_series import IndexedSequenceDataset
    engineered,names=engineer_frame(frame,runtime.prep['history'])
    engineered[names]=runtime.prep['scaler'].transform(engineered[names])
    sequences=IndexedSequenceDataset(engineered,names,'temperature_c',dataset_id='thermal',
        sampling_frequency='2s',window_size=SEQUENCE,require_target=False)
    batch=sequences.materialize()
    estimates=infer_bundle(runtime.bundle,batch.inputs) if len(sequences) else []
    by_stamp={pd.Timestamp(t,tz='UTC'):float(y) for t,y in zip(batch.target_timestamps,estimates)}
    for row in frame.to_dict('records'):
        if dropout:row.update(temperature_c=None,humidity_pct=None,sensor_status='DISCONNECTED',mqtt_connected=False)
        result=runtime.update(row,prediction_override=by_stamp.get(pd.Timestamp(row['timestamp'])));result['data_source']='OFFLINE_REPLAY';result['simulated_fault']=dropout
        records.append(result)
    return records


def live_loop(duration_seconds=60,callback=None,stop_event=None,model=None):
    """Independent two-second hardware deadline: never waits for MQTT to permit inference."""
    require_local_hardware()
    from .configuration import load_config
    from .hardware_client import HardwareClient
    from .mqtt_client import SensorSubscriber
    from .data_validator import utc_now
    config=load_config();hardware=HardwareClient(config);subscriber=SensorSubscriber(config)
    runtime=ThermalRuntime(model=model);start=time.monotonic();tick=0;records=[]
    try:
        subscriber.start()
        while time.monotonic()-start<duration_seconds and not (stop_event and stop_event.is_set()):
            deadline=start+tick*config['interval_seconds'];now=time.monotonic()
            if now<deadline:
                if stop_event:stop_event.wait(deadline-now)
                else:time.sleep(deadline-now)
            if stop_event and stop_event.is_set():break
            if time.monotonic()-start>=duration_seconds:break
            sample=hardware.sample();event,status,_=subscriber.select(time.monotonic())
            row={'timestamp':utc_now(),**sample['values'],'temperature_c':event.get('temperature_c') if status=='VALID' else None,
                 'humidity_pct':event.get('humidity_pct') if status=='VALID' else None,'sensor_status':status,
                 'hardware_status':sample['status'],'mqtt_connected':subscriber.connected and subscriber.subscribed}
            result=runtime.update(row);result.update(data_source='LIVE_HARDWARE',simulated_fault=False)
            records.append(result)
            if callback:callback(result)
            tick+=1
            while start+tick*config['interval_seconds']<time.monotonic():tick+=1
    finally:
        subscriber.close();hardware.close()
    return records


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--seconds',type=float,default=60);p.add_argument('--rows',type=int,default=150)
    args=p.parse_args()
    results=live_loop(args.seconds,lambda r:print(json.dumps(r,allow_nan=False),flush=True)) if args.live else replay(limit=args.rows)
    print(json.dumps(results[-1] if results else {'status':'NO_OBSERVATIONS'},allow_nan=False))
