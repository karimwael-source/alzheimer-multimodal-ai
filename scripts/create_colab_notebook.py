"""Create a self-contained Colab experiment from a real extracted feature cache."""
import base64,hashlib,json
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[1]
def main():
    sources={str(p.relative_to(ROOT)).replace('\\','/'):p.read_text(encoding='utf8')
             for folder in ['alzheimer','tests'] for p in (ROOT/folder).glob('*.py')}
    for name in ['verify_results.py','acquire_exploratory.py','prepare_exploratory.py']:
        sources['scripts/'+name]=(ROOT/'scripts'/name).read_text(encoding='utf8')
    cache={}
    for name in ['features.npz','patients.json','extraction.json']:
        path=ROOT/'data/processed'/name
        if path.exists():
            b=path.read_bytes();cache[name]=dict(base64=base64.b64encode(b).decode(),sha256=hashlib.sha256(b).hexdigest())
    if cache and len(cache)!=3:raise ValueError('Partial feature cache')
    md=nbformat.v4.new_markdown_cell;code=nbformat.v4.new_code_cell
    nb=nbformat.v4.new_notebook()
    nb.metadata.update(kernelspec=dict(display_name='Python 3',language='python',name='python3'),colab=dict(name='Alzheimer_Colab.ipynb',provenance=[]))
    setup="""from pathlib import Path
import os,sys,json,subprocess,base64,hashlib,zipfile
PROJECT=Path('/content/alzheimer_project')
PROJECT.mkdir(exist_ok=True)
"""
    setup+='SOURCES='+repr(sources)+'\nCACHE='+repr(cache)+'\n'
    setup+="""for relative,contents in SOURCES.items():
    p=PROJECT/relative
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(contents,encoding='utf8')
for name,item in CACHE.items():
    b=base64.b64decode(item['base64'])
    assert hashlib.sha256(b).hexdigest()==item['sha256']
    p=PROJECT/'data/processed'/name
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes(b)
print('Real feature-cache files embedded:',len(CACHE))
"""
    nb.cells=[
      md('# Exploratory CN / MCI / AD classification\n**Ahmed Barakat — 202200168; Karim Wael — 202202212**\n\n'+
         ('Genuine MRI feature rows and clinical records are embedded. Running all cells trains and evaluates classifiers in Colab; CNN+ViT features were extracted from real original MRI in the recorded Google Colab run. Full acquisition/extraction source is included.' if cache else 'Real-data acquisition is in progress. No genuine feature cache is embedded yet.')+
         '\n\n**Severe source confounding:** AD is from OASIS-1, MCI from MiND, and CN from both. MRI protocols differ; MMSE versus MoCA identifies source. Patient-level splitting does not remove this shortcut. This is a pipeline demonstration, not a validated diagnostic system. No ADNI data, invented scores or CDR-to-MCI relabelling are used.'),
      code(setup),
      md('## Dependencies and contract checks\nCPU is sufficient for classifier training on the extracted features. Synthetic fixtures verify software contracts; they are not scientific data.'),
      code("""packages=['pandas','scikit-learn==1.6.1','nibabel==5.3.2','pydicom==3.0.1','Pillow','matplotlib','joblib','requests']
subprocess.run([sys.executable,'-m','pip','install','-q',*packages],check=True)
env=os.environ.copy()
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:env[key]='4'
def run(*args):
    result=subprocess.run([sys.executable,*args],cwd=PROJECT,env=env,capture_output=True,text=True)
    print(result.stdout)
    if result.stderr:print(result.stderr)
    result.check_returncode()
run('-m','unittest','discover','-s','tests','-v')
"""),
      md('## Inspect actual cohort\nEach row is an independent participant, not an MRI slice. Both CN sources occur in each partition. IDs, diagnosis and CDR never enter model inputs.'),
      code("""if not CACHE:raise RuntimeError('No genuine feature cache yet. Finish real acquisition/extraction first.')
import numpy as np,pandas as pd
z=np.load(PROJECT/'data/processed/features.npz',allow_pickle=False)
print('MRI feature dimensions:',z['images'].shape)
print(pd.crosstab([z['cohorts'],z['split']],z['labels'],rownames=['source','partition']))
print(json.loads((PROJECT/'data/processed/extraction.json').read_text())['limitations'])
"""),
      md('## Train and evaluate in Colab\nFrozen ResNet18+ViT B16 features use training-only scaling/PCA. Clinical TF-IDF vocabulary fits training patients only. Independently train MRI-only, text-only and concatenated deep classifiers, plus logistic baselines. Validation loss controls early stopping; validation macro F1 selects the unimodal comparator. All models share the same patient test set. Seeds43/44 repeat fusion optimization on that fixed split.'),
      code("""for seed in [42,43,44]:run('-m','alzheimer.train','--seed',str(seed))
run('-m','alzheimer.evaluate')
run('scripts/verify_results.py')
proof=json.loads((PROJECT/'results/seed_42/verification.json').read_text())
assert proof['status']=='PASS'
print(proof['model_checks'],'checkpoint runs independently replayed and verified')
"""),
      code("""from IPython.display import display,Image
folder=PROJECT/'results/seed_42'
display(pd.read_csv(folder/'metrics.csv'))
print((folder/'paired_comparison.json').read_text())
audit=json.loads((folder/'confounding_audit.json').read_text())
print('Source/instrument-only diagnostic:',audit['test_metrics'])
display(pd.read_csv(folder/'cohort_metrics.csv'))
display(Image(filename=str(folder/'figures/model_comparison.png')))
display(Image(filename=str(folder/'figures/confusion_matrices.png')))
"""),
      md('## Reproduce original MRI extraction (optional, several GB)\nAll source is embedded. Run scripts/acquire_exploratory.py, scripts/prepare_exploratory.py, then python -m alzheimer.features --manifest data/exploratory/paired_manifest.json. Original WUSTL OASIS images and OpenNeuro MiND images are used. The original clinical table is mirrored with provenance because the OASIS website was unavailable. MiND uses baseline participant-level clinical pairing; exact assessment-to-scan interval is unavailable. OASIS clinical IDs match MRI session IDs. The original study documents probableAD for CDR>0; CDR is excluded as input.'),
      md('## Export aggregate measured outputs\nThe ZIP excludes raw MRI and per-patient predictions. This notebook itself embeds pseudonymous feature rows and actual clinical values from the public research datasets.'),
      code("""output=Path('/content/Alzheimer_aggregate_results.zip')
allowed=['metrics.csv','detailed_metrics.json','paired_comparison.json','seed_sensitivity.csv','config.json','selection.json','confounding_audit.json','cohort_metrics.csv','verification.json']
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as archive:
    for seed in [42,43,44]:
        folder=PROJECT/f'results/seed_{seed}'
        for name in allowed:
            path=folder/name
            if path.exists():archive.write(path,path.relative_to(PROJECT))
        for path in (folder/'figures').glob('*.png'):archive.write(path,path.relative_to(PROJECT))
print('Saved',output,output.stat().st_size,'bytes')
# Optional download:
# from google.colab import files
# files.download(str(output))
"""),
      md('## Interpretation\nReport measured results even if fusion loses. Any gain is conditional on this small, confounded convenience sample. Different instruments are not interchangeable, and clinical scores may overlap diagnostic criteria. Source/instrument-only performance exposes shortcuts. No prospective, external-validation or clinical deployment claim is supported.\n\nSources: [MiND](https://openneuro.org/datasets/ds007857/versions/1.0.3), [OASIS-1](https://sites.wustl.edu/oasisbrains/home/oasis-1/), Marcus etal2007, Gagnon etal2019. Full links and pairing evidence are retained in extraction.json.')]
    nbformat.write(nb,ROOT/'Alzheimer_Colab.ipynb')
    print('Notebook written; actual feature cache embedded:',bool(cache))
if __name__=='__main__':main()

