"""Actual training with shared lazy samples and collision-safe experiments."""
from dataclasses import asdict, replace
import copy
import hashlib
from pathlib import Path
import random
import time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from config import HERE, TrainingConfig, benchmark, setup
from model import LSTMRegressor, ModelConfig
from utils.data_pipeline import prepare_dataset
from utils.model_adapters import adapt_for_model
from utils.persistence import create_experiment

class TorchWindows(Dataset):
    def __init__(self, partition):
        self.adapter = adapt_for_model(partition, 'lstm')
    def __len__(self):
        return len(self.adapter)
    def __getitem__(self, index):
        sample = self.adapter[index]
        return torch.from_numpy(sample.inputs.copy()), torch.tensor(sample.target, dtype=torch.float32)

def loader(partition, config, *, shuffle=False, limit=None):
    data = TorchWindows(partition)
    if limit is not None:
        data = Subset(data, range(min(limit, len(data))))
    return DataLoader(data, batch_size=config.batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(config.seed))

def epoch(model, batches, device, optimizer=None, clip=1.):
    model.train(optimizer is not None)
    squared = absolute = count = 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y in batches:
            x, y = x.to(device), y.to(device)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(x)
            loss = torch.nn.functional.mse_loss(prediction, y)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite training/validation loss.')
            if optimizer is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip, error_if_nonfinite=True)
                optimizer.step()
            squared += loss.item() * len(y)
            absolute += (prediction - y).abs().sum().item()
            count += len(y)
    if not count:
        raise ValueError('No supervised sequences available.')
    return squared / count, absolute / count

def train(dataset_id, config=None, architecture=None, *, smoke=False, prepared=None, resume=None):
    config = config or TrainingConfig()
    device = setup(config)
    prepared = prepared or prepare_dataset(dataset_id, config=replace(benchmark(),random_seed=config.seed))
    if prepared.dataset_id != dataset_id or prepared.config.random_seed != config.seed:
        raise ValueError('Prepared dataset/seed disagrees with training configuration.')
    architecture = architecture or ModelConfig(len(prepared.feature_names))
    model = LSTMRegressor(architecture).to(device)
    run = create_experiment('lstm', dataset_id, prepared=prepared,
        objective='SMOKE ONLY: first 256 training/validation sequences' if smoke else 'Full common benchmark',
        model_hyperparameters=asdict(architecture), training_configuration={**asdict(config), 'resolved_device':str(device), 'smoke':smoke})
    run.set_status('RUNNING')
    run.save_preparation(prepared)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=.5)
    history, best, best_loss, stale, start_epoch = [], None, float('inf'), 0, 1
    training = loader(prepared.train, config, shuffle=True, limit=256 if smoke else None)
    validation = loader(prepared.validation, config, limit=256 if smoke else None)
    if resume:
        state = torch.load(resume, map_location=device, weights_only=False)
        if state['dataset_id'] != dataset_id or state['feature_names'] != list(prepared.feature_names) or state['architecture'] != asdict(architecture) or state['training_configuration'] != asdict(config):
            run.set_status('FAILED', failure_reason='Incompatible resume configuration; no training performed.')
            raise ValueError('Resume requires identical dataset, schema, architecture and training configuration.')
        source_checkpoint = Path(resume).resolve()
        run.save_json('resume_provenance','resume_provenance.json',dict(source_checkpoint=str(source_checkpoint),
            source_sha256=hashlib.sha256(source_checkpoint.read_bytes()).hexdigest(),completed_source_epoch=state['epoch']))
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        history, best, best_loss, stale, start_epoch = state['history'], state['best'], state['best_loss'], state['stale'], state['epoch'] + 1
        torch.set_rng_state(state['torch_rng'].cpu()); np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        training.generator.set_state(state['loader_rng'].cpu())
        if device.type == 'cuda': torch.cuda.set_rng_state_all([value.cpu() for value in state['cuda_rng']])
    started = time.perf_counter()
    interrupted = False
    try:
        for number in range(start_epoch, min(config.epochs, 2) + 1 if smoke else config.epochs + 1):
            tick = time.perf_counter()
            lr = optimizer.param_groups[0]['lr']
            tl, tm = epoch(model, training, device, optimizer, config.gradient_clip)
            vl, vm = epoch(model, validation, device)
            improved = vl < best_loss
            if improved:
                best_loss, stale = vl, 0
                best = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
            else:
                stale += 1
            scheduler.step(vl)
            history.append(dict(epoch=number, train_loss=tl, validation_loss=vl, train_mae=tm, validation_mae=vm,
                learning_rate=lr, epoch_duration_seconds=time.perf_counter()-tick, is_best_epoch=improved, early_stopping=stale >= config.patience))
            state = dict(dataset_id=dataset_id, feature_names=list(prepared.feature_names), architecture=asdict(architecture), training_configuration=asdict(config),
                model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), history=history, best=best,
                best_loss=best_loss, stale=stale, epoch=number, torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                python_rng=random.getstate(), loader_rng=training.generator.get_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type=='cuda' else [])
            # This explicitly designated recovery file is replaced atomically after each complete epoch.
            recovery = run.directory / 'checkpoints'; recovery.mkdir(exist_ok=True)
            torch.save(state, recovery / 'resume.tmp'); (recovery / 'resume.tmp').replace(recovery / 'resume.pt')
            print(f'{dataset_id} epoch {number}: train={tl:.6g} validation={vl:.6g} seconds={history[-1]["epoch_duration_seconds"]:.2f}', flush=True)
            if stale >= config.patience:
                break
    except KeyboardInterrupt:
        interrupted = True
    except Exception as exc:
        if best is not None:
            run.save_history(pd.DataFrame(history))
            run.save_torch_checkpoint(best, architecture_configuration=asdict(architecture), relative='checkpoints/best_model.pt')
            if (run.directory/'checkpoints/resume.pt').exists():
                run.register_artifact('resume_checkpoint','checkpoints/resume.pt')
        run.set_status('FAILED', failure_reason=repr(exc))
        raise
    if best is None:
        run.set_status('FAILED', failure_reason='Interrupted before first complete epoch.')
        raise RuntimeError('No complete validation-selected checkpoint.')
    run.save_history(pd.DataFrame(history))
    run.save_torch_checkpoint(best, architecture_configuration=asdict(architecture), relative='checkpoints/best_model.pt')
    run.register_artifact('resume_checkpoint', 'checkpoints/resume.pt')
    run.save_json('training_summary', 'training_summary.json', dict(best_epoch=min(history,key=lambda r:r['validation_loss'])['epoch'],
        best_validation_loss=best_loss, training_seconds=time.perf_counter()-started, parameters=model.parameter_count(),
        interrupted=interrupted, smoke=smoke, early_stopped=stale >= config.patience, completed_epochs=len(history),
        status='INTERRUPTED' if interrupted else 'SMOKE_ONLY' if smoke else 'COMPLETED',
        estimated_full_epoch_seconds=np.mean([r['epoch_duration_seconds'] for r in history]) * (len(prepared.train)/min(256,len(prepared.train)) if smoke else 1)))
    run.set_status('FAILED' if interrupted else 'COMPLETED', failure_reason='User interruption; best checkpoint preserved.' if interrupted else None)
    print('RUN', run.directory, flush=True)
    return run
