
import argparse
import json
from pathlib import Path

def main():
    from datasets import load_dataset
    p=argparse.ArgumentParser()
    p.add_argument('--dataset',required=True)
    p.add_argument('--config')
    p.add_argument('--split',required=True)
    p.add_argument('--revision',default='main')
    p.add_argument('--text-field',default='text')
    p.add_argument('--max-documents',type=int,default=10000)
    p.add_argument('--output',required=True)
    a=p.parse_args()
    if a.max_documents<1: p.error('--max-documents must be positive')
    ds=load_dataset(a.dataset,a.config,split=a.split,revision=a.revision,streaming=True)
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
    count=0
    with out.open('w') as f:
        for i,row in enumerate(ds):
            text=row[a.text_field]
            if not isinstance(text,str) or not text.strip(): continue
            f.write(json.dumps(dict(text=text,source=a.dataset,config=a.config,
                                    split=a.split,source_row=i,revision=a.revision))+'\n')
            count+=1
            if count>=a.max_documents: break
    print(f'Wrote {count} documents to {out}')

if __name__=='__main__': main()
