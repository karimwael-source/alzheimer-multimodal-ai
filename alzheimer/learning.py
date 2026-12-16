"""Training-only feature transforms and deep MRI/text/fusion classifiers."""
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer


def fit_preprocessing(images,text,train):
    scaler=StandardScaler().fit(images[train])
    pca=PCA(n_components=min(8,len(train)-1,images.shape[1]),svd_solver='full')
    components=pca.fit_transform(scaler.transform(images[train]))
    component_scaler=StandardScaler().fit(components)
    tfidf=TfidfVectorizer(ngram_range=(1,2),max_features=2000,sublinear_tf=True,token_pattern=r'(?u)\b\w+\b')
    tfidf.fit([text[i] for i in train])
    return dict(scaler=scaler,pca=pca,component_scaler=component_scaler,tfidf=tfidf)


def transform_preprocessing(prep,images,text):
    return [np.clip(prep['component_scaler'].transform(prep['pca'].transform(prep['scaler'].transform(images))),-10,10).astype(np.float32),
            prep['tfidf'].transform(text).toarray().astype(np.float32)]


class MultimodalNet(nn.Module):
    def __init__(self,dimensions,branches=(0,1)):
        super().__init__();self.branches=tuple(branches)
        self.projectors=nn.ModuleDict({str(i):nn.Sequential(nn.Linear(dimensions[i],32),nn.LayerNorm(32),nn.ReLU(),nn.Dropout(.4)) for i in branches})
        self.head=nn.Sequential(nn.Linear(32*len(branches),16),nn.ReLU(),nn.Dropout(.4),nn.Linear(16,3))

    def forward(self,arrays):
        return self.head(torch.cat([self.projectors[str(i)](arrays[i]) for i in self.branches],1))
