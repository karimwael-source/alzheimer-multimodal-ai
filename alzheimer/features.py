"""Frozen CNN and ViT extraction from real MRI, pooled at the patient level."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ.setdefault(key,'4')
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision
from torchvision.models import resnet18,ResNet18_Weights,vit_b_16,ViT_B_16_Weights
from .data import CLASSES,load_manifest,clinical_text,patient_split,assert_patient_split

ROOT=Path(__file__).resolve().parents[1]


def normalize_slice(array):
    a=np.asarray(array,dtype=np.float32)
    if a.ndim!=2:raise ValueError('MRI slice must be two-dimensional grayscale')
    if not np.isfinite(a).all():raise ValueError('Nonfinite MRI pixel values')
    low,high=np.percentile(a,[1,99])
    if high<=low:return np.zeros(a.shape,dtype=np.uint8)
    return (np.clip((a-low)/(high-low),0,1)*255).astype(np.uint8)


def read_slices(path):
    path=Path(path);name=path.name.lower()
    if name.endswith(('.nii','.nii.gz')):
        import nibabel as nib
        volume=nib.as_closest_canonical(nib.load(path)).get_fdata(dtype=np.float32)
        if volume.ndim!=3:raise ValueError('NIfTI must contain a single three-dimensional MRI volume')
        return [volume[:,:,i] for i in range(volume.shape[2])]
    if name.endswith('.npy'):
        a=np.load(path,allow_pickle=False)
        if a.ndim==2:return [a]
        if a.ndim==3:return [a[i] for i in range(a.shape[0])]
        raise ValueError('NPY MRI must be HxW or slices x H x W')
    if name.endswith('.dcm'):
        import pydicom
        ds=pydicom.dcmread(path)
        a=ds.pixel_array.astype(np.float32)*float(getattr(ds,'RescaleSlope',1))+float(getattr(ds,'RescaleIntercept',0))
        if a.ndim!=2:raise ValueError('Provide ordered single-frame grayscale DICOM slices')
        if getattr(ds,'PhotometricInterpretation','')=='MONOCHROME1':a=a.max()-a
        return [a]
    if name.endswith(('.png','.jpg','.jpeg','.tif','.tiff')):
        return [np.asarray(Image.open(path).convert('L'))]
    raise ValueError('Unsupported MRI file format')


def prepare_patient(paths,base,max_slices=12):
    slices=[];hashes=[]
    for name in paths:
        path=Path(name)
        if not path.is_absolute():path=base/path
        digest=hashlib.sha256(path.read_bytes()).hexdigest();hashes.append(digest)
        slices.extend(read_slices(path))
    good=[normalize_slice(a) for a in slices]
    good=[a for a in good if np.std(a)>1]
    if not good:raise ValueError('No nonconstant usable MRI slices')
    # Preserve the supplied series ordering; NIfTI is canonical axial order.
    if len(good)>max_slices:
        ix=np.unique(np.linspace(int(.15*len(good)),max(int(.85*len(good))-1,0),max_slices).astype(int))
        good=[good[i] for i in ix]
    return good,hashes


def encode(slices,model,transform,device):
    tensors=[transform(Image.fromarray(a).convert('RGB')) for a in slices]
    values=[]
    with torch.inference_mode():
        for i in range(0,len(tensors),4):
            values.append(model(torch.stack(tensors[i:i+4]).to(device)).cpu().numpy())
    values=np.concatenate(values)
    return np.r_[values.mean(0),values.std(0)].astype(np.float32)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--manifest',required=True);parser.add_argument('--data-root');parser.add_argument('--device',default='auto');args=parser.parse_args()
    manifest=Path(args.manifest).resolve();base=Path(args.data_root).resolve() if args.data_root else manifest.parent
    records=load_manifest(manifest,base)
    output=ROOT/'data/processed';output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    prepared=[];file_owners={};pixel_owners={};hashes=[];pixel_hashes=[]
    for row in records:
        slices,digests=prepare_patient(row['mri_paths'],base)
        for digest in digests:
            if digest in file_owners and file_owners[digest]!=row['patient_id']:
                raise ValueError('Identical MRI file assigned to different patients; resolve before splitting')
            file_owners[digest]=row['patient_id']
        pixel_digest=hashlib.sha256()
        for image in slices:
            pixel_digest.update(np.asarray(image.shape,dtype=np.int64).tobytes());pixel_digest.update(image.tobytes())
        pixel_sha=pixel_digest.hexdigest()
        if pixel_sha in pixel_owners and pixel_owners[pixel_sha]!=row['patient_id']:
            raise ValueError('Identical normalized MRI pixels assigned to different patients')
        pixel_owners[pixel_sha]=row['patient_id']
        prepared.append(slices);hashes.append(digests);pixel_hashes.append(pixel_sha)
    start=time.time();image_features=[]
    for name,constructor,weights in [('cnn',resnet18,ResNet18_Weights.IMAGENET1K_V1),('vit',vit_b_16,ViT_B_16_Weights.IMAGENET1K_V1)]:
        model=constructor(weights=weights)
        if name=='cnn':model.fc=torch.nn.Identity()
        else:model.heads=torch.nn.Identity()
        model.eval().to(device)
        for p in model.parameters():p.requires_grad_(False)
        encoded=[]
        for i,slices in enumerate(prepared):
            encoded.append(encode(slices,model,weights.transforms(),device))
            print(f'{name}: {i+1}/{len(records)} patients encoded',flush=True)
        image_features.append(np.stack(encoded));del model
        if device=='cuda':torch.cuda.empty_cache()
    x=np.concatenate(image_features,axis=1);ids=np.array([r['patient_id'] for r in records],dtype=str)
    labels=np.array([CLASSES.index(r['label']) for r in records]);cohorts=np.array([r.get('cohort','unspecified') for r in records])
    split=patient_split(labels,42,cohorts if len(set(cohorts))>1 else None)
    assert_patient_split(ids,labels,split)
    text=[clinical_text(r['clinical']) for r in records]
    if not np.isfinite(x).all():raise ValueError('Nonfinite extracted feature')
    np.savez_compressed(output/'features.npz',images=x,ids=ids,labels=labels,split=split,cohorts=cohorts)
    paired=[dict(patient_id=r['patient_id'],visit_id=r['visit_id'],label=r['label'],cohort=r.get('cohort','unspecified'),provenance=r['provenance'],text=t,clinical=r['clinical'],split=s,mri_hashes=h,pixel_sha256=pixel_sha)
            for r,t,s,h,pixel_sha in zip(records,text,split,hashes,pixel_hashes)]
    (output/'patients.json').write_text(json.dumps(paired,indent=2),encoding='utf-8')
    evidence=dict(status='REAL_DATA_EXTRACTED',scope='MRI plus genuine recorded clinical and cognitive assessment fields',
        patients=len(records),class_counts={c:int((labels==i).sum()) for i,c in enumerate(CLASSES)},
        split_counts={s:int((split==s).sum()) for s in ['train','validation','test']},
        feature_shape=list(x.shape),cnn='ResNet18 IMAGENET1K_V1 frozen; 512 per slice; mean and standard deviation',
        vit='ViT B16 IMAGENET1K_V1 frozen; 768 per slice; mean and standard deviation',
        preprocessing='Finite grayscale MRI; 1st/99th percentile normalization per slice; up to12 central uniformly spaced slices; RGB channel replication; torchvision weight transforms.',
        limitations=['ImageNet encoders are not MRI-specialized.','No common skull stripping, spatial registration or scanner harmonization.','Clinical scores can overlap diagnostic criteria.',
        'Multi-cohort exploratory demonstration: AD only OASIS1, MCI only MiND, CN in both. Cohort and diagnosis remain confounded.',
        'MMSE versus MoCA instrument identity can reveal cohort; scores are not equivalent.',
        'MiND baseline clinical-to-MRI time interval is not reported.'],
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        input_source_provenance=[r['provenance'] for r in records],device=device,seconds=time.time()-start,
        versions=dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__))
    (output/'extraction.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps({k:evidence[k] for k in ['patients','class_counts','split_counts','feature_shape','device']},indent=2))


if __name__=='__main__':main()
