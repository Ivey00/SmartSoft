"""Stage an explicit Docker source allowlist; never traverse local training directories."""
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'deployment/build-context'


def prepare():
    if DEST.exists():
        if DEST.resolve().parent != (ROOT/'deployment').resolve():
            raise ValueError('Unsafe build context')
        shutil.rmtree(DEST)
    def copy(path):
        if path.is_file():
            target=DEST/path.relative_to(ROOT)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,target)
    for name in ('Dockerfile','.dockerignore','requirements-production.txt','requirements-production-lock.txt'):
        copy(ROOT/name)
    for name in ('unpack_bundle.py','validate_models.py','golden-model-parity.json'):
        copy(ROOT/'deployment'/name)
    for path in (ROOT/'deployment/bundle').glob('*'):copy(path)
    for path in (ROOT/'configs').glob('*.json'):copy(path)
    backend=ROOT/'smart-soft-saas-backend'
    for name in ('app_environment.py','model_bridge.py','web_api.py','production_server.py'):copy(backend/name)
    for path in (backend/'utils').glob('*.py'):copy(path)
    for family in ('CNN','LINEAR-REGRESSION','LSTM','MLP'):
        for name in ('inference.py','model.py','config.py','README.md'):
            copy(backend/'smart-sensors-models'/family/name)
    for name in ('__init__.py','pipeline.py','runtime.py','service.py','storage.py','sensor_mapping.py','data_validator.py'):
        copy(backend/'thermal_monitoring'/name)
    frontend=ROOT/'smart-soft-saas-frontend'
    for name in ('package.json','package-lock.json','tsconfig.json','vite.config.ts','index.html'):copy(frontend/name)
    for name in ('src','public'):
        for path in (frontend/name).rglob('*'):copy(path)
    print(DEST)


if __name__=='__main__':prepare()
