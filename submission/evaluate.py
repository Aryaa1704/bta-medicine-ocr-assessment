import csv, argparse
from pathlib import Path
ap=argparse.ArgumentParser(); ap.add_argument('--preds',required=True); ap.add_argument('--labels',required=True); a=ap.parse_args()
p={r['filename']:r['prediction'] for r in csv.DictReader(open(a.preds,encoding='utf-8'))}; rows=list(csv.DictReader(open(a.labels,encoding='utf-8-sig')))
n=sum(r['Images'] in p for r in rows); exact=sum(p.get(r['Images'],'').strip().lower()==r['Text'].strip().lower() for r in rows)
print({'matched':n,'exact_accuracy':exact/max(n,1)})
