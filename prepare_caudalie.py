"""Prepare a private local train/test sample; Python standard library only."""
import csv, re, random, unicodedata, json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
def read(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def clean(s):
    s=unicodedata.normalize('NFKC', s)
    s=re.sub(r'https?://\S+|www\.\S+',' ',s,flags=re.I)
    s=re.sub(r'[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}',' ',s)
    s=re.sub(r'(?<!\w)(?:\+?7|8)[\s(.-]*\d{3}[\s).-]*\d{3}[\s.-]*\d{2}[\s.-]*\d{2}(?!\w)',' ',s)
    return ' '.join(s.split())

def main():
    raw=read('reviews_2026.csv')
    refs=defaultdict(set)
    for r in read('review_cards_2026.csv'):
        if r['sku'].strip():refs[r['id']].add(r['sku'].strip())
    parent={}
    def root(x):
        parent.setdefault(x,x)
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    def union(a,b):
        ra,rb=root(a),root(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    seen=set()
    by_text=defaultdict(list)
    for r in raw:
        stars=r['rating'].strip()
        id_=r['id']
        txt=clean(r['body'])
        if id_ in seen or stars not in '1 2 3 4 5'.split() or not txt or not refs[id_]:continue
        if r.get('text_partial','').lower() in {'true','1','yes'}:continue
        seen.add(id_)
        by_text[txt.casefold()].append((txt,int(stars)<=3,sorted(refs[id_])))
    entries=[]
    for group in by_text.values():
        if len({r[1] for r in group})>1:continue
        txt,y,_=group[0]
        skus=sorted({s for row in group for s in row[2]})
        for b in skus:union(skus[0],b)
        entries.append((txt,int(y),skus))
    partitions=defaultdict(list)
    for txt,y,skus in entries:partitions[root(skus[0])].append((txt,y,skus))
    keys=sorted(partitions)
    if len(keys)<2:raise ValueError('Not enough independent SKU groups.')
    total=len(entries); pos=sum(y for _,y,_ in entries)
    sizes={g:len(partitions[g]) for g in keys}
    positives={g:sum(y for _,y,_ in partitions[g]) for g in keys}
    rng=random.Random(42); best=None
    for _ in range(5000):
        subset=set(rng.sample(keys,rng.randint(1,len(keys)-1)))
        n=sum(sizes[g] for g in subset); p=sum(positives[g] for g in subset)
        if not (0<p<n and 0<pos-p<total-n):continue
        loss=abs(n/total-.25)+abs(p/pos-.25)
        if best is None or loss<best[0]:best=(loss,subset)
    if best is None:raise ValueError('Could not retain both classes in both sets.')
    test_keys=best[1]
    result={}
    for name in ('train','test'):
        result[name]=[r for g in keys if (g in test_keys)==(name=='test') for r in partitions[g]]
    assert not ({s for _,_,ss in result['train'] for s in ss}&{s for _,_,ss in result['test'] for s in ss})
    assert not ({s.casefold() for s,_,_ in result['train']}&{s.casefold() for s,_,_ in result['test']})
    out=HERE/'caudalie_experiment_private'
    out.mkdir(exist_ok=True)
    stats={}
    for name,data in result.items():
        with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['text','label_low_rating']);w.writerows((s,y) for s,y,_ in data)
        stats[name]={'rows':len(data),'stars_1_to_3':sum(y for _,y,_ in data),'stars_4_to_5':sum(1-y for _,y,_ in data),'skus':len({s for _,_,ss in data for s in ss})}
        print(name.upper(),json.dumps(stats[name]))
    (out/'split_summary.json').write_text(json.dumps({'raw_reviews':len(raw),'sample_reviews':total,'sku_overlap':0,'exact_normalized_text_overlap':0,'seed':42,'splits':stats}, indent=2),encoding='utf-8')
    print('SKU overlap: 0. Exact normalized text overlap: 0.')
    print('Done. Keep the CSV files local; contact masking is not full anonymization.')

if __name__=='__main__':
    try: main()
    except (OSError,ValueError,KeyError) as e:
        print('ERROR:',e)
        raise SystemExit(1)
