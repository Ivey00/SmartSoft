"""PowerShell-friendly entry point. Test evaluation is always explicit."""
import argparse
import json
import hashlib
from dataclasses import replace
from config import HERE, ROOT, TASKS, TrainingConfig, benchmark, setup

def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('stage', choices=['prepare','smoke','train','optimize','evaluate','supervision','notebook','integrity','finalize'])
    p.add_argument('--dataset',choices=[*TASKS,'all'],default='all')
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--learning-rate',type=float,default=.001); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='auto'); p.add_argument('--threads',type=int,default=2)
    p.add_argument('--max-trials',type=int,default=3); p.add_argument('--resume'); p.add_argument('--run')
    p.add_argument('--evaluate-test',action='store_true')
    args = p.parse_args()
    settings = TrainingConfig(epochs=args.epochs,batch_size=args.batch_size,learning_rate=args.learning_rate,seed=args.seed,device=args.device,threads=args.threads)
    setup(settings)
    if args.stage == 'finalize':
        if not args.evaluate_test: p.error('Finalization requires --evaluate-test after validation-based selection.')
        from notebook_support import selected_runs, comparison, execute_notebook
        from evaluate import evaluate
        from supervision_experiment import supervise
        from verify_study import verify
        runs = selected_runs()
        if set(runs) != set(TASKS): p.error('All four full training runs must complete before finalization.')
        for task,run in runs.items():
            print('Finalizing',task,flush=True)
            if 'metrics' not in run.manifest['artifact_paths']: evaluate(run.directory,evaluate_test=True)
            if not (run.directory/'supervision/results.json').exists(): supervise(run.directory)
        comparison(); execute_notebook(); verify(); return
    if args.stage == 'integrity':
        hashes = {f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((ROOT/'datasets').rglob('*.csv')) if 'reports' not in f.parts}
        destination = HERE/'results'/'integrity'; destination.mkdir(parents=True,exist_ok=True)
        before = destination/'before.json'
        if not before.exists(): before.write_text(json.dumps(hashes,indent=2))
        else:
            assert json.loads(before.read_text()) == hashes, 'Raw source hashes changed!'
            (destination/'after.json').write_text(json.dumps(hashes,indent=2))
        print('CSV SHA256 verified:',len(hashes)); return
    if args.stage == 'notebook':
        from notebook_support import execute_notebook
        execute_notebook(); return
    tasks = TASKS if args.dataset=='all' else (args.dataset,)
    for task in tasks:
        if args.stage == 'prepare':
            from utils.data_pipeline import prepare_dataset
            prepared = prepare_dataset(task, config=benchmark())
            target = HERE/'results'/'preparation'/task; target.mkdir(parents=True,exist_ok=True)
            prepared.save_artifacts(target); print(json.dumps(prepared.metadata,indent=2))
        elif args.stage in ('smoke','train'):
            from train import train
            train(task,settings,smoke=args.stage=='smoke',resume=args.resume)
        elif args.stage=='optimize':
            from optimize import optimize
            optimize(task,replace(settings,epochs=min(settings.epochs,20)),args.max_trials)
        else:
            if not args.run: p.error('--run is required for evaluation/supervision')
            if args.dataset=='all': p.error('Select the run dataset explicitly.')
            from utils.persistence import ExperimentRun
            if ExperimentRun(args.run).manifest['dataset_id'] != task: p.error('--run dataset mismatch')
            if args.stage=='evaluate':
                from evaluate import evaluate
                print(evaluate(args.run,evaluate_test=args.evaluate_test))
            else:
                from supervision_experiment import supervise
                supervise(args.run)

if __name__=='__main__': main()
