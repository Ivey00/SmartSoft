"""Explicit runtime capabilities. Development is the unchanged local default."""
import os
from pathlib import Path, PureWindowsPath


def environment():
    value=os.environ.get('SMARTSOFT_ENV','development').strip().lower()
    if value not in {'development','production'}:
        raise ValueError('SMARTSOFT_ENV must be development or production')
    return value


def is_production():
    return environment()=='production'


def low_memory():
    """Conservative production default; never alter the local research workflow."""
    return is_production() and os.environ.get('SMARTSOFT_LOW_MEMORY','1')=='1'


def release_memory():
    """Return freed request buffers to Linux when its allocator supports trimming."""
    if not low_memory():return
    import gc
    gc.collect()
    if os.name=='posix':
        import ctypes
        allocator=ctypes.CDLL(None)
        trim=getattr(allocator,'malloc_trim',None)
        if trim is not None:trim(0)


def require_local_hardware():
    if is_production():
        raise PermissionError('Local hardware capabilities are not available')


def capabilities():
    return {'local_hardware':not is_production(),'recorded_replay':True,'model_inference':True}


def project_path(value,root):
    """Resolve portable bundle references; retain legacy Windows artifacts locally."""
    text=str(value).replace('\\','/')
    candidate=Path(text)
    if candidate.is_absolute() and candidate.exists():return candidate.resolve()
    if PureWindowsPath(text).is_absolute():
        marker='/smart-soft-saas-backend/'
        if marker not in text:raise ValueError('Cannot relocate legacy artifact path')
        text='smart-soft-saas-backend/'+text.split(marker,1)[1]
    resolved=(Path(root)/text).resolve()
    if not resolved.is_relative_to(Path(root).resolve()):raise ValueError('Artifact path escapes project')
    return resolved
