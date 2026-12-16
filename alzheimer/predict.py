"""Restore preprocessing and predict using real cached patient features."""
from pathlib import Path
import joblib
import numpy as np
import torch
from .learning import transform_preprocessing,MultimodalNet


def predict(model_dir,name,images,text):
    model_dir=Path(model_dir);prep=joblib.load(model_dir/'preprocessing.joblib')
    arrays=transform_preprocessing(prep,images,text);path=model_dir/f'{name}.pt'
    if path.exists():
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
        model=MultimodalNet(checkpoint['dimensions'],checkpoint['branches']);model.load_state_dict(checkpoint['state_dict']);model.eval()
        with torch.inference_mode():return model([torch.from_numpy(a) for a in arrays]).softmax(1).numpy()
    checkpoint=joblib.load(model_dir/f'{name}.joblib')
    return checkpoint['model'].predict_proba(np.concatenate([arrays[i] for i in checkpoint['branches']],axis=1))
