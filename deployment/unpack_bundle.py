"""Verify and safely unpack the approved, trusted deployment bundle."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import tempfile


def unpack(source,destination):
    source,destination=Path(source),Path(destination).resolve()
    manifest=json.loads((source/'manifest.json').read_text())
    destination.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile() as combined:
        digest=hashlib.sha256()
        for part in manifest['parts']:
            if Path(part['name']).name!=part['name']:raise ValueError('Invalid bundle part path')
            data=(source/part['name']).read_bytes()
            if len(data)!=part['bytes'] or hashlib.sha256(data).hexdigest()!=part['sha256']:raise ValueError('Bundle part integrity failure')
            digest.update(data);combined.write(data)
        if digest.hexdigest()!=manifest['archive_sha256']:raise ValueError('Bundle archive integrity failure')
        combined.seek(0)
        with tarfile.open(fileobj=combined,mode='r:gz') as archive:
            for member in archive.getmembers():
                if not member.isfile() or not (destination/member.name).resolve().is_relative_to(destination):raise ValueError('Unsafe archive entry')
            archive.extractall(destination,filter='data')
    inventory=json.loads((destination/'bundle-inventory.json').read_text())
    for name,entry in inventory['files'].items():
        with (destination/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=entry['export_sha256']:raise ValueError(f'Export hash failure: {name}')
    print(f'Verified {len(inventory["files"])} exported files; {len(inventory["models"])} models')


if __name__=='__main__':unpack(sys.argv[1],sys.argv[2])
