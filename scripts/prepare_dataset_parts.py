import json,time,hashlib,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
meta=json.loads((ROOT/'data/dataset_remote_export.json').read_text())
small=4*1024*1024;group=12;large=small*group
parts=ROOT/'data/export_parts'/meta['sha256'][:12]
out=ROOT/'build/dataset-parts';out.mkdir(parents=True,exist_ok=True)
manifest={'archive':'exploratory_dataset.zip','bytes':meta['bytes'],'sha256':meta['sha256'],'patients':72,'parts':[]}
for number,start in enumerate(range(0,meta['bytes'],large),1):
 offsets=list(range(start,min(start+large,meta['bytes']),small))
 files=[parts/f'{offset:012d}.bin' for offset in offsets]
 while not all(p.exists() and p.stat().st_size==min(small,meta['bytes']-offset) for p,offset in zip(files,offsets)):time.sleep(2)
 time.sleep(.5)
 name=f'exploratory_dataset.zip.part{number:02d}';target=out/name;tmp=target.with_suffix('.partial');h=hashlib.sha256()
 with tmp.open('wb') as f:
  for p in files:
   data=p.read_bytes();h.update(data);f.write(data)
 tmp.replace(target)
 manifest['parts'].append({'file':name,'bytes':target.stat().st_size,'sha256':h.hexdigest()})
 print('READY',number,target.stat().st_size,flush=True)
(out/'dataset_parts.json').write_text(json.dumps(manifest,indent=2))
h=hashlib.sha256()
for part in manifest['parts']:
 with (out/part['file']).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
assert h.hexdigest()==meta['sha256']
(out/'all_parts_verified.json').write_text(json.dumps({'verified':True,'parts':len(manifest['parts']),'sha256':h.hexdigest()}))
print('ALL_PARTS_VERIFIED',len(manifest['parts']),flush=True)
