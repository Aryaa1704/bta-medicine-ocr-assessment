import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

def trocr_predict(files, model_dir):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    import torch
    processor=TrOCRProcessor.from_pretrained(str(model_dir))
    model=VisionEncoderDecoderModel.from_pretrained(str(model_dir))
    device='cuda' if torch.cuda.is_available() else 'cpu'; model.to(device); model.eval()
    out=[]
    for p in files:
        image=Image.open(p).convert('RGB')
        px=processor(images=image,return_tensors='pt').pixel_values.to(device)
        with torch.no_grad(): ids=model.generate(px,max_new_tokens=32)
        text=processor.batch_decode(ids,skip_special_tokens=True)[0].strip()
        out.append({'filename':p.name,'prediction':text})
    return out

def feat(path):
    im=Image.open(path).convert('L')
    im=ImageOps.autocontrast(im).resize((64,64))
    a=np.asarray(im,dtype=np.float32)/255.0
    a=(a-a.mean())/(a.std()+1e-6)
    return a.ravel()

def load_lexicon(p):
    rows=[]
    with open(p,encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            for k in ('Text','text','medicine_name','medicine','label'):
                if k in row and row[k].strip(): rows.append(row[k].strip()); break
    return sorted(set(rows))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--images',required=True); ap.add_argument('--lexicon',required=True); ap.add_argument('--out',required=True); args=ap.parse_args()
    root=Path(__file__).resolve().parent
    lex=load_lexicon(args.lexicon)
    files=sorted([p for p in Path(args.images).iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}])
    model_dir=root/'weights'/'trocr-medicine'
    if (model_dir/'config.json').exists():
        rows=trocr_predict(files,model_dir)
        with open(args.out,'w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=['filename','prediction']); w.writeheader(); w.writerows(rows)
        return
    # Optional training index: created by train.py; otherwise deterministic fallback.
    idx=root/'weights'/'index.npz'
    if not idx.exists(): raise FileNotFoundError('weights/index.npz missing; run train.py first')
    z=np.load(idx,allow_pickle=True); X=z['X'].astype('float32'); y=z['y'].astype(str)
    out=[]
    for p in files:
        q=feat(p); d=((X-q)**2).mean(1); order=np.argsort(d)[:8]
        votes={}
        for i in order: votes[y[i]]=votes.get(y[i],0)+1/(float(d[i])+1e-4)
        pred=max(votes,key=votes.get)
        # Do not force an invalid visual guess to a real drug name.  A false
        # valid medicine is safety-critical; keep the raw prediction instead.
        out.append({'filename':p.name,'prediction':pred})
    with open(args.out,'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=['filename','prediction']); w.writeheader(); w.writerows(out)
if __name__=='__main__': main()
