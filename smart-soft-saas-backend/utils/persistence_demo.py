"""Separate, explicitly synthetic result discovery; never a trained model run."""

from pathlib import Path
import json
from .config import DATASETS_DIR
from .demo_data import synthetic_predictions, synthetic_history
from .metrics import evaluate_regression
from .persistence import create_experiment, discover_runs, export_experiment_index


def generate_persistence_demo():
    root=DATASETS_DIR/'reports'/'persistence_demo'
    root.mkdir(parents=True,exist_ok=True)
    run=create_experiment('SYNTHETIC-estimator-A','SYNTHETIC-co',root=root,synthetic_demo=True,
        objective='Synthetic shared schema/persistence demonstration only; no trained model',
        training_configuration={'synthetic_fixture':True,'model_trained':False,'device':'cpu'})
    run.set_status('RUNNING')
    data=synthetic_predictions()
    run.save_predictions(data)
    run.save_history(synthetic_history())
    metric=evaluate_regression(data.actual,data.predicted,target_unit='synthetic units',dataset_id='SYNTHETIC-co',sample_ids=data.sample_id)
    run.save_metrics({'validation':metric})
    run.set_status('COMPLETED'); run.generate_report()
    index=export_experiment_index(root,root/f"index-{run.manifest['run_id']}.json",include_synthetic=True)
    (root/'README.md').write_text('# Synthetic persistence demonstrations\n\nOnly synthetic signals, estimates and loss records. No model or fake checkpoint is created. Each invocation makes a new collision-resistant run; existing results are never deleted or overwritten. Synthetic runs are excluded from normal discovery unless explicitly requested.\n',encoding='utf-8')
    return {'run':str(run.directory),'index':str(index),'synthetic_runs':len(discover_runs(root,include_synthetic=True))}


if __name__=='__main__': print(json.dumps(generate_persistence_demo(),indent=2))
