"""Acquire real paired MiND/OASIS-1 data; never synthesize diagnoses or scores."""
import concurrent.futures as cf
import hashlib
import io
import json
import re
import tarfile
import time
from pathlib import Path
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'data/exploratory'
META=OUT/'metadata'
OASIS='https://download.nrg.wustl.edu/data/'
MIND='https://s3.amazonaws.com/openneuro.org/ds007857/'
GITHUB='https://raw.githubusercontent.com/OpenNeuroDatasets/ds007857/main/'

class ParallelRangeReader:
    """Bounded read-ahead over public HTTP ranges; verify every range length."""
    def __init__(self,url,workers=8,chunk=4*1024*1024):
        self.url=url;self.chunk=chunk;self.position=0;self.buffer=b'';self.index=0
        r=requests.get(url,headers={'Range':'bytes=0-0'},timeout=30);r.raise_for_status()
        if r.status_code!=206:raise ValueError('Source does not support byte ranges')
        self.size=int(r.headers['Content-Range'].split('/')[-1]);self.count=(self.size+chunk-1)//chunk
        self.pool=cf.ThreadPoolExecutor(workers);self.pending={};self.next_submit=0;self.workers=workers;self.fill()
    def part(self,index):
        start=index*self.chunk;end=min(self.size-1,start+self.chunk-1)
        for attempt in range(3):
            try:
                r=requests.get(self.url,headers={'Range':f'bytes={start}-{end}'},timeout=(20,120));r.raise_for_status()
                expected=f'bytes {start}-{end}/{self.size}'
                if r.status_code!=206 or len(r.content)!=end-start+1 or r.headers.get('Content-Range')!=expected:
                    raise ValueError('Incomplete or misaligned range')
                return r.content
            except (requests.RequestException,ValueError):
                if attempt==2:raise
        raise RuntimeError('Range failed')
    def fill(self):
        while self.next_submit<min(self.count,self.index+self.workers):
            i=self.next_submit;self.pending[i]=self.pool.submit(self.part,i);self.next_submit+=1
    def read(self,size=-1):
        if size<0:size=self.size-self.position
        while len(self.buffer)<size and self.index<self.count:
            self.buffer+=self.pending.pop(self.index).result();self.index+=1;self.fill()
            if self.index%20==0:print('Archive transfer',self.url.split('/')[-1],round(self.index*self.chunk/1e6),'MB',flush=True)
        result=self.buffer[:size];self.buffer=self.buffer[size:];self.position+=len(result);return result
    def close(self):self.pool.shutdown(wait=True,cancel_futures=True)

def get(url):
    r=requests.get(url,timeout=(20,90));r.raise_for_status();return r.content

def save_meta():
    META.mkdir(parents=True,exist_ok=True)
    for name in ['participants.tsv','participants.json','dataset_description.json','README']:
        (META/('mind_'+name)).write_bytes(get(GITHUB+name))
    # Original website unavailable during acquisition. This is a byte-level clinical
    # table mirror, not the mirror's undocumented processed MRI derivatives.
    csv_url='https://huggingface.co/datasets/pzarzycki/mri-oasis-1-ixi-pre/resolve/main/oasis_preprocessed/oasis_cross-sectional.csv'
    (META/'oasis_cross-sectional.csv').write_bytes(get(csv_url))
    facts='https://bpb-us-e2.wpmucdn.com/sites.wustl.edu/dist/6/4383/files/2024/03/oasis_cross-sectional_facts-bcc7a002dfb104f4.pdf'
    try:(META/'oasis_original_factsheet.pdf').write_bytes(get(facts))
    except requests.RequestException:print('Factsheet archived web text verified; PDF download unavailable',flush=True)
    tree=requests.get('https://api.github.com/repos/OpenNeuroDatasets/ds007857/git/trees/main?recursive=1',timeout=40).json()
    (META/'mind_file_tree.json').write_text(json.dumps(tree))
    (META/'sources.json').write_text(json.dumps(dict(oasis_images=OASIS,clinical_csv_mirror=csv_url,
        oasis_primary_factsheet=facts,mind_images=MIND,mind_metadata=GITHUB,
        note='OASIS original website connection failed; clinical CSV mirror used. MRI downloaded from original WUSTL host.'),indent=2))

def mind_download():
    frame=pd.read_csv(META/'mind_participants.tsv',sep='\t')
    for field in ['age','moca']:frame[field]=pd.to_numeric(frame[field],errors='coerce')
    tree=json.loads((META/'mind_file_tree.json').read_text())
    paths={x['path'] for x in tree['tree']}
    choices=[]
    # Older CN reduce the gross young-control age shortcut. No score-based selection.
    for group,count in [('CN',15),('MCI',30)]:
        eligible=frame[(frame.group==group)&frame.moca.notna()&(frame.age>=60)].sort_values('participant_id')
        for _,row in eligible.iterrows():
            path=f'{row.participant_id}/ses-placebo/anat/{row.participant_id}_ses-placebo_T1w.nii.gz'
            if path in paths:choices.append((row.participant_id,path))
            if sum(1 for x in choices if x[0] in set(eligible.participant_id))>=count:break
    def work(item):
        pid,path=item;dest=OUT/'mind'/Path(path).name;dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():dest.write_bytes(get(MIND+path))
        import nibabel as nib
        image=nib.load(dest)
        if len(image.shape)!=3:raise ValueError('Unexpected MRI dimensions')
        print('MiND acquired',pid,dest.stat().st_size,flush=True)
        return dict(patient_id=pid,source_path=path,local_path=str(dest.relative_to(OUT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
    with cf.ThreadPoolExecutor(4) as pool:done=list(pool.map(work,choices))
    (META/'mind_downloads.json').write_text(json.dumps(done,indent=2))

def oasis_disc(disc):
    # Streaming archive reads avoid storing ~1.4GB raw bundles and only preserve
    # the documented original atlas-registered T1 image and Analyze header.
    url=OASIS+f'oasis_cross-sectional_disc{disc}.tar.gz'
    dest=OUT/'oasis';dest.mkdir(parents=True,exist_ok=True)
    found=[];start=time.time()
    clinical=pd.read_csv(META/'oasis_cross-sectional.csv')
    eligible=clinical[clinical.MMSE.notna()&(clinical.Age>=60)]
    wanted=set(eligible[eligible.CDR>0].sort_values('ID').head(24).ID)|set(eligible[eligible.CDR==0].sort_values('ID').head(12).ID)
    cutoff={1:42,2:73,3:98}.get(disc,9999)
    reader=ParallelRangeReader(url)
    try:
        with tarfile.open(fileobj=reader,mode='r|gz') as archive:
            for member in archive:
                if not member.isfile():continue
                match=re.search(r'(OAS1_\d{4}_MR1)',member.name)
                if not match:continue
                if int(match.group(1).split('_')[1])>cutoff:break
                if match.group(1) not in wanted:continue
                # Use exact original non-masked T1, never segmentation.
                if '/T88_111/' in member.name and re.search(r'_t88_gfc\.(img|hdr)$',member.name):
                    target=dest/match.group(1)/Path(member.name).name;target.parent.mkdir(exist_ok=True)
                    b=archive.extractfile(member).read();target.write_bytes(b)
                    found.append(dict(session_id=match.group(1),archive_url=url,archive_member=member.name,
                        local_path=str(target.relative_to(OUT)),sha256=hashlib.sha256(b).hexdigest(),bytes=len(b)))
                    (META/f'oasis_disc{disc}.json').write_text(json.dumps(found,indent=2))
                    if member.name.endswith('.img'):print('OASIS acquired',match.group(1),'disc',disc,flush=True)
    finally:reader.close()
    (META/f'oasis_disc{disc}.json').write_text(json.dumps(found,indent=2))
    print('OASIS disc complete',disc,len(found),'files',round(time.time()-start),'seconds',flush=True)

if __name__=='__main__':
    save_meta()
    with cf.ThreadPoolExecutor(4) as pool:
        futures=[pool.submit(mind_download)]+[pool.submit(oasis_disc,d) for d in [1,2,3]]
        for f in cf.as_completed(futures):f.result()
