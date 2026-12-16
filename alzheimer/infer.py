"""Fresh-MRI research inference; not a clinical diagnostic service."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torchvision.models import resnet18,ResNet18_Weights,vit_b_16,ViT_B_16_Weights
from .data import clinical_text,CLASSES
from .features import prepare_patient,encode
from .predict import predict

ROOT=Path(__file__).resolve().parents[1]

def image_features(paths,device='auto'):
    torch.set_num_threads(4)
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'cpu'
    slices,_=prepare_patient(paths,Path.cwd());features=[]
    for name,constructor,weights in [('cnn',resnet18,ResNet18_Weights.IMAGENET1K_V1),('vit',vit_b_16,ViT_B_16_Weights.IMAGENET1K_V1)]:
        model=constructor(weights=weights)
        if name=='cnn':model.fc=torch.nn.Identity()
        else:model.heads=torch.nn.Identity()
        model.eval().to(device)
        features.append(encode(slices,model,weights.transforms(),device));del model
        if device=='cuda':torch.cuda.empty_cache()
    return np.concatenate(features)[None,:]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--mri',nargs='+',required=True)
    parser.add_argument('--mmse',type=float);parser.add_argument('--moca',type=float)
    parser.add_argument('--age',type=float);parser.add_argument('--sex',choices=['male','female','other','unknown'])
    parser.add_argument('--device',default='auto');parser.add_argument('--model',default='neural_fusion')
    parser.add_argument('--model-dir',default=str(ROOT/'models/seed_42'));args=parser.parse_args()
    fields={k:v for k,v in dict(mmse=args.mmse,moca=args.moca,age_years=args.age,sex=args.sex).items() if v is not None}
    if args.mmse is None and args.moca is None:parser.error('Supply an actually recorded MMSE or MoCA score; never invent one')
    text=clinical_text(fields);x=image_features(args.mri,args.device)
    p=predict(args.model_dir,args.model,x,[text])[0]
    print(json.dumps(dict(predicted_class=CLASSES[int(p.argmax())],probabilities={c:float(v) for c,v in zip(CLASSES,p)},
        interpretation='Exploratory research output only. Training source and diagnosis are confounded; this is not a validated clinical diagnosis.'),indent=2))

if __name__=='__main__':main()
