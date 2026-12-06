"""Export existing fitted artifacts and recorded results; never fit or alter sources."""
import argparse
from dataclasses import is_dataclass, fields
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path, PurePath, PurePosixPath
import re
import shutil
import sys
import tarfile
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'smart-soft-saas-backend'))
import joblib


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def text(value):
    # Portable paths in metadata, without leaking a developer username/home.
    variants=(str(ROOT),ROOT.as_posix(),str(ROOT).replace('\\','\\\\'))
    for prefix in variants:
        if value.startswith(prefix+'/') or value.startswith(prefix+'\\'):
            return value[len(prefix)+1:].replace('\\','/')
        value=value.replace(prefix,'${PROJECT_ROOT}')
    value=re.sub(r'[A-Za-z]:[\\/](?:Users|home)[\\/][^\s"<>]+','[local-path]',value)
    return value


def portable(value,memo=None):
    """Rewrite path metadata in loaded copies; retain all fitted numerical arrays."""
    memo={} if memo is None else memo
    if isinstance(value,str):return text(value)
    if isinstance(value,PurePath):return PurePosixPath(text(str(value)).replace('\\','/'))
    if value is None or isinstance(value,(int,float,bool,bytes)):return value
    if id(value) in memo:return memo[id(value)]
    memo[id(value)]=value
    if isinstance(value,dict):
        for key,item in list(value.items()):
            normalized=text(key).replace('\\','/') if isinstance(key,str) else key
            value.pop(key)
            value[normalized]='[redacted]' if str(key).lower() in {'username','hostname','computer_name','password','token','api_key','secret'} else portable(item,memo)
    elif isinstance(value,list):
        for i,item in enumerate(value):value[i]=portable(item,memo)
    elif isinstance(value,tuple):
        result=tuple(portable(v,memo) for v in value);memo[id(value)]=result;return result
    elif hasattr(value,'__dict__') and not type(value).__module__.startswith(('numpy','torch')):
        for key,item in list(vars(value).items()):object.__setattr__(value,key,portable(item,memo))
    return value


def prepare():
    deployment=ROOT/'deployment'
    stage=deployment/'staging'/('export-'+uuid.uuid4().hex[:10])
    output=deployment/'bundle'
    stage.mkdir(parents=True);output.mkdir(parents=True,exist_ok=True)
    copied={};models=[]
    def copy(source):
        source=Path(source).resolve()
        if not source.is_relative_to(ROOT) or not source.is_file():raise ValueError(f'Unsafe/missing source {source}')
        relative=source.relative_to(ROOT)
        if relative.as_posix() in copied:return stage/relative
        target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True)
        original=sha(source)
        if source.suffix=='.joblib':joblib.dump(portable(joblib.load(source)),target,compress=3)
        elif source.suffix in {'.json','.ipynb'}:
            obj=portable(json.loads(source.read_text(encoding='utf-8-sig')))
            target.write_text(json.dumps(obj,ensure_ascii=True,indent=2,allow_nan=False),encoding='utf-8')
        elif source.suffix in {'.md','.html'}:
            target.write_text(text(source.read_text(encoding='utf-8-sig')),encoding='utf-8')
        else:shutil.copyfile(source,target)
        if sha(source)!=original:raise RuntimeError('Source changed during export')
        copied[relative.as_posix()]={'source_sha256':original,'export_sha256':sha(target),'bytes':target.stat().st_size}
        return target
    def run(folder):
        m=json.loads((folder/'manifest.json').read_text(encoding='utf-8-sig'))
        for relative in m['artifact_paths'].values():copy(folder/relative)
        target=copy(folder/'manifest.json')
        exported=json.loads(target.read_text())
        exported['artifact_sha256']={key:sha(stage/folder.relative_to(ROOT)/relative) for key,relative in exported['artifact_paths'].items()}
        target.write_text(json.dumps(exported,indent=2,ensure_ascii=True),encoding='utf-8')
        copied[target.relative_to(stage).as_posix()]['export_sha256']=sha(target)
        models.append({'dataset':m['dataset_id'],'family':m['model_id'],'run':folder.relative_to(ROOT).as_posix()})
    base=ROOT/'smart-soft-saas-backend/smart-sensors-models'
    for file in sorted(base.glob('*/results/*/*/manifest.json')):
        m=json.loads(file.read_text(encoding='utf-8-sig'))
        if m['status']=='COMPLETED' and not m['synthetic_demo'] and not (m.get('training_configuration') or {}).get('smoke'):
            run(file.parent)
    expected={(task,family) for task in ('co','nox','so2','o3','co2','co2_esp32') for family in ('linear','mlp','cnn','lstm')}
    if {(m['dataset'],m['family']) for m in models}!=expected:raise RuntimeError('Missing gas/CO2 model family/task')
    thermal=ROOT/'smart-soft-saas-backend/thermal_monitoring'
    d=json.loads((thermal/'artifacts/deployment.json').read_text())
    for folder in d['runs'].values():run(Path(folder))
    copy(thermal/'artifacts/deployment.json')
    copy(ROOT/'datasets/AirQualityUCI.csv')
    for path in (ROOT/'datasets').rglob('PRSA_Data_*.csv'):copy(path)
    copy(ROOT/'datasets/processed/bolzano_2024_hourly.csv')
    source=ROOT/'datasets/thermal_monitoring/raw/thermal_20261205T161934_f945ae5f2553.csv'
    copy(source);copy(source.with_suffix('.metadata.json'))
    # Preserve all recorded scientific reports/figures; exclude raw transport journals/configuration.
    for directory in (ROOT/'datasets/reports',ROOT/'datasets/thermal_monitoring/reports',thermal/'reports',thermal/'notebooks'):
        for path in directory.rglob('*'):
            if path.is_file() and path.name!='sensor_mapping.json' and path.suffix.lower() in {'.json','.csv','.png','.gif','.html','.js','.md','.ipynb'}:copy(path)
    inventory={'format':1,'created_at':datetime.now(timezone.utc).isoformat(),'models':models,'files':copied,
               'policy':'Numerical fitted state unchanged; portable metadata/joblib paths. No secrets/configs/transports. No model fitting.'}
    (stage/'bundle-inventory.json').write_text(json.dumps(inventory,indent=2),encoding='utf-8')
    archive=stage.parent/(stage.name+'.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=6) as stream:
        for path in sorted(stage.rglob('*')):
            if not path.is_file():continue
            info=stream.gettarinfo(str(path),arcname=path.relative_to(stage).as_posix())
            info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
            with path.open('rb') as f:stream.addfile(info,f)
    digest=sha(archive);parts=[]
    with archive.open('rb') as stream:
        while chunk:=stream.read(40*1024*1024):
            name=f'assets-{digest[:12]}.part{len(parts)+1:03}'
            target=output/name;target.write_bytes(chunk)
            parts.append({'name':name,'bytes':len(chunk),'sha256':sha(target)})
    manifest={'format':1,'archive_sha256':digest,'archive_bytes':archive.stat().st_size,'parts':parts,
              'models':models,'files':len(copied),'uncompressed_bytes':sum(v['bytes'] for v in copied.values()),
              'stage':stage.relative_to(ROOT).as_posix()}
    previous=json.loads((output/'manifest.json').read_text()) if (output/'manifest.json').exists() else {}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    current={p['name'] for p in parts}
    for old in previous.get('parts',[]):
        name=old['name']
        if name not in current and re.fullmatch(r'assets-[0-9a-f]{12}\.part[0-9]{3}',name):
            (output/name).unlink(missing_ok=True)
    print(json.dumps(manifest,indent=2));return manifest


if __name__=='__main__':prepare()
