"""Package actual verified experiment below the submission limit."""
import hashlib,json
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT.parent/'Ahmed_Barakat_Karim_Wael_Alzheimer_AI_UNDER_20MB.zip'
def main():
 proof=json.loads((ROOT/'results/seed_42/verification.json').read_text())
 if proof.get('status')!='PASS':raise RuntimeError('Actual verified results required')
 paths=set()
 for folder in ['alzheimer','scripts','tests','models','results']:
  paths.update(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ['.pyc','.log'])
 for p in (ROOT/'data/processed').glob('*'):
  if p.is_file() and p.suffix in ['.json','.npz','.csv']:paths.add(p)
 for name in ['README.md','requirements.txt','Alzheimer_Colab.ipynb','Alzheimer_Colab_Executed.ipynb','docs/Ahmed_Barakat_Karim_Wael_Alzheimer_Report.docx','docs/SUBMISSION_README.md','docs/scientific_review.md','docs/cloud_delivery.json','data/exploratory/paired_manifest.json']:
  p=ROOT/name
  if not p.is_file():raise FileNotFoundError(p)
  paths.add(p)
 for p in (ROOT/'data/exploratory/metadata').glob('*'):
  if p.is_file() and p.name!='mind_file_tree.json':paths.add(p)
 manifest={'authors':[{'name':'Ahmed Barakat','student_id':'202200168'},{'name':'Karim Wael','student_id':'202202212'}],'task':'Exploratory CN/MCI/AD using real MRI and same-patient recorded cognitive assessments','limitations':['AD only OASIS1, MCI only MiND; cohort/instrument confounding','MiND exact assessment-to-MRI interval unavailable'],'files':[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(paths)]}
 index=ROOT/'docs/submission_file_manifest.json';index.write_text(json.dumps(manifest,indent=2));paths.add(index)
 with ZipFile(DEST,'w',ZIP_DEFLATED,compresslevel=9) as z:
  for p in sorted(paths):z.write(p,(Path(ROOT.name)/p.relative_to(ROOT)).as_posix())
 with ZipFile(DEST) as z:
  if z.testzip() is not None:raise RuntimeError('ZIP integrity failure')
 size=DEST.stat().st_size
 if size>=20_000_000:raise RuntimeError('Exceeds20MB')
 receipt={'path':str(DEST),'bytes':size,'files':len(paths),'sha256':hashlib.sha256(DEST.read_bytes()).hexdigest(),'zip_integrity':'PASS'}
 (ROOT/'docs/package_verification.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt,indent=2))
if __name__=='__main__':main()
