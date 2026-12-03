"""Small reproducible validation-only search, with full benchmark windows."""
from dataclasses import replace
import random
from config import TrainingConfig, HERE, benchmark
from model import ModelConfig
from train import train
from utils.data_pipeline import prepare_dataset
from utils.persistence import ExperimentRun

def optimize(dataset_id, config=None, max_trials=3):
    config = config or TrainingConfig(epochs=20, patience=5)
    if max_trials < 1 or max_trials > 12: raise ValueError('Trial budget must be 1..12.')
    prepared = prepare_dataset(dataset_id, config=replace(benchmark(),random_seed=config.seed))
    rng = random.Random(config.seed)
    rows = []
    for trial in range(max_trials):
        architecture = ModelConfig(len(prepared.feature_names), hidden_size=rng.choice([32,64,128]),
            second_hidden_size=rng.choice([16,32,64]), dropout=rng.choice([.1,.2,.3]), dense_size=rng.choice([16,32]))
        settings = replace(config, learning_rate=rng.choice([.0003,.001,.003]), batch_size=rng.choice([32,64,128]))
        import json
        try:
            run = train(dataset_id,settings,architecture,prepared=prepared)
            summary = json.loads(run.read_artifact('training_summary').read_text())
            rows.append(dict(trial=trial, run_directory=str(run.directory), architecture=architecture.__dict__,
                configuration=settings.__dict__, validation_mse=summary['best_validation_loss'], best_epoch=summary['best_epoch'],
                training_seconds=summary['training_seconds'], status=summary['status']))
        except Exception as exc:
            rows.append(dict(trial=trial,architecture=architecture.__dict__,configuration=settings.__dict__,
                validation_mse=None,status='FAILED',failure_reason=repr(exc)))
    successful = [row for row in rows if row['status']=='COMPLETED']
    if not successful:
        import uuid
        destination = HERE/'results'/'comparison'; destination.mkdir(parents=True,exist_ok=True)
        (destination/f'failed_search_{dataset_id}_{uuid.uuid4().hex[:8]}.json').write_text(json.dumps(rows,indent=2))
        raise RuntimeError('No successful optimization trials; failure records preserved.')
    selected = min(successful,key=lambda r:r['validation_mse'])
    run = ExperimentRun(selected['run_directory'])
    run.save_json('optimization','optimization.json',dict(trials=rows, selected_trial=selected['trial'], criterion='minimum validation MSE; test never consulted'))
    return run
