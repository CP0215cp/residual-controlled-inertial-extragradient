"""Hash release files and verify a ZIP without including environments or QA."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse, hashlib, json

ROOT = Path(__file__).resolve().parents[3]
SKIP = {'.venv','__pycache__','node_modules','.git'}

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--zip', action='store_true');args=ap.parse_args()
    manifest_path=ROOT/'SHA256SUMS.json'
    files=sorted(p for p in ROOT.rglob('*') if p.is_file() and p!=manifest_path and not any(v in SKIP for v in p.relative_to(ROOT).parts) and p.suffix not in {'.pyc','.tmp'})
    manifest={p.relative_to(ROOT).as_posix():dict(bytes=p.stat().st_size,sha256=sha(p)) for p in files}
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    report={'files':len(files),'bytes':sum(v['bytes'] for v in manifest.values()),'manifest':str(manifest_path)}
    if args.zip:
        target=ROOT.with_suffix('.zip')
        with ZipFile(target,'w',ZIP_DEFLATED,compresslevel=6) as z:
            for p in files+[manifest_path]:z.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
        with ZipFile(target) as z:
            assert z.testzip() is None
            for name,record in manifest.items():assert hashlib.sha256(z.read(ROOT.name+'/'+name)).hexdigest()==record['sha256'],name
        report.update(archive=str(target),archive_sha256=sha(target),verified_members=len(manifest)+1)
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
