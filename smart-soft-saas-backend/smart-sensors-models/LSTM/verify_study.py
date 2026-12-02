"""Verify real checkpoints, aligned predictions, hashes, and complete notebooks."""
import json
import hashlib
import subprocess
import numpy as np
import pandas as pd
import nbformat
from config import HERE, ROOT, TASKS, benchmark
from inference import LSTMPredictor
from notebook_support import selected_runs
from utils.persistence import read_predictions
from utils.metrics import evaluate_regression
from utils.data_pipeline import prepare_dataset

def verify(require_complete=True):
    runs=selected_runs()
    before=json.loads((HERE/'results/integrity/before.json').read_text())
    after={path:hashlib.sha256((ROOT/path).read_bytes()).hexdigest() for path in before}
    assert len(before)==13 and before==after, 'Source integrity failure'
    (HERE/'results/integrity/after.json').write_text(json.dumps(after,indent=2))
    rows=[]
    for task in TASKS:
        if task not in runs:
            if require_complete: raise AssertionError(f'{task} has no complete model')
            continue
        run=runs[task]
        for key in run.manifest['artifact_paths']: run.read_artifact(key)
        predictor=LSTMPredictor(run.directory)
        if 'metrics' not in run.manifest['artifact_paths']:
            if require_complete: raise AssertionError(f'{task} has no final evaluation')
            continue
        data=read_predictions(run)
        saved=json.loads(run.read_artifact('metrics').read_text())
        prepared=prepare_dataset(task,config=predictor.fitted['config'])
        for partition,frame in data.groupby('partition',sort=False):
            source=getattr(prepared,partition).sequences
            assert len(frame)==len(source)
            # Check the complete canonical sample identity vector, not just endpoints.
            identities=[]; actual=[]
            for batch in source.iter_batches(1024):
                identities.extend(batch.sample_ids); actual.extend(batch.original_targets)
            assert np.array_equal(frame.sample_id.to_numpy(),np.array(identities))
            np.testing.assert_allclose(frame.actual,actual,rtol=1e-12,atol=1e-12)
            computed=evaluate_regression(frame.actual,frame.predicted,target_unit=run.manifest['target_unit'],dataset_id=task,sample_ids=frame.sample_id)
            for name,value in computed['metrics'].items():
                np.testing.assert_allclose(value,saved[partition]['metrics'][name],rtol=1e-7,atol=1e-8)
            sample=source[0]
            prediction=predictor.predict_scaled(sample.inputs[None],feature_names=prepared.feature_names)[0]
            np.testing.assert_allclose(prediction,frame.predicted.iloc[0],rtol=1e-6,atol=1e-6)
            rows.append(dict(dataset=task,partition=partition,sequences=len(source),sample_alignment='VERIFIED',metric_roundtrip='VERIFIED'))
        summary=json.loads(run.read_artifact('training_summary').read_text())
        history=pd.read_csv(run.read_artifact('history'))
        assert np.isfinite(history[['train_loss','validation_loss']].to_numpy()).all()
        assert int(history.loc[history.validation_loss.idxmin(),'epoch'])==summary['best_epoch']
        if require_complete:
            assert (run.directory/'supervision/results.json').is_file()
            assert (run.directory/'evaluation_final/predictions.html').is_file()
            for path in (run.directory/'supervision').glob('*.csv'):
                simulation=pd.read_csv(path)
                assert not simulation.loc[~simulation.inputs_available,'estimate_available'].any()
    notebook=HERE/'notebooks/LSTM_Complete_Analysis.ipynb'
    if require_complete:
        document=nbformat.read(notebook,as_version=4)
        code=[c for c in document.cells if c.cell_type=='code']
        assert code and all(c.execution_count is not None for c in code)
        assert not any(o.output_type=='error' for c in code for o in c.outputs)
        assert notebook.with_suffix('.html').exists()
    branch=subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()
    assert branch=='LSTM-By-Firdaous'
    changed=subprocess.check_output(['git','diff','--name-only','HEAD'],cwd=ROOT,text=True).splitlines()
    assert all(path.startswith('smart-soft-saas-backend/smart-sensors-models/LSTM/') for path in changed)
    result=dict(branch=branch,raw_csv_integrity='13/13 SHA256 MATCH',evaluations=rows,
        tests=json.loads((HERE/'results/test_results.json').read_text()) if (HERE/'results/test_results.json').exists() else 'NOT_RECORDED',
        notebook='EXECUTED' if require_complete else 'NOT_CHECKED',other_model_comparison='NOT_PERFORMED',optimization='NOT_EXECUTED_CPU_BUDGET')
    (HERE/'results/verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result

if __name__=='__main__': verify()
