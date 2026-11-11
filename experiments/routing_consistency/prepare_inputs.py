"""Pre-specify and select real texts without looking at predictions/routing."""
import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import tokenizers

CORPORA=[('boolq','passage'),('lambada_openai','text'),('hellaswag','ctx'),('arc_challenge','question')]


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,required=True);p.add_argument('--samples-dir',type=Path,required=True);p.add_argument('--tokenizer',type=Path,required=True);args=p.parse_args()
    SOURCE=args.samples_dir.resolve();TOKENIZER=args.tokenizer.resolve()
    t=time.perf_counter();root=args.out_dir.resolve()
    root.mkdir(parents=True,exist_ok=False)
    plan={'created_at_Asia_Shanghai':datetime.now(timezone(timedelta(hours=8))).isoformat(),
          'models':['PMR-V3'],'seed':42,'documents_per_corpus':32,
          'corpora':dict(CORPORA),'min_tokens':16,'max_tokens':1024,'add_special_tokens':False,
          'text_policy':'raw selected document field only; no answer options, synthetic endings, correctness or routing based selection',
          'selection':'deduplicate whitespace-normalized text and source group; PCG64(42), 32 texts per corpus without replacement',
          'source_groups':'BoolQ article title before --; HellaSwag source_id; LAMBADA doc_hash; ARC question id',
          'pair_sampling':'per document PCG64(SeedSequence([42,sequence_index])); min(5000,n*(n-1)/2) unordered pairs; all pairs if fewer than 5000',
          'primary_estimands':'equal-document mean of within-document across-layer average distance ratios; descriptive pooled bins',
          'uncertainty':'2000 corpus-stratified document-cluster bootstrap resamples, seed 20261106; layers/token pairs stay together',
          'proof':'per-layer Dobrushin coefficient of auxiliary row-normalized recorded B with explicit floating residual correction',
          'limits':'dataset test/validation provenance does not establish pretraining exclusion; source-book identity unavailable for LAMBADA',
          'no_training':True,'no_upload':True,'archive_read_only':True}
    with (root/'EXPERIMENT_PLAN.json').open('x',encoding='utf-8') as f:json.dump(plan,f,indent=2,ensure_ascii=False)
    tok=tokenizers.Tokenizer.from_file(str(TOKENIZER))
    rng=np.random.Generator(np.random.PCG64(42));selected=[];source_info=[];seen_global=set()
    for corpus,field in CORPORA:
        path=SOURCE/(corpus+'.jsonl');eligible=[];seen_group=set();seen_text=set();total=0
        for line in path.open(encoding='utf-8'):
            total+=1;r=json.loads(line);d=r['doc'];text=d[field]
            normalized=' '.join(text.split());textsha=hashlib.sha256(normalized.encode()).hexdigest()
            if corpus=='boolq':group=text.split(' -- ',1)[0] if ' -- ' in text else textsha
            elif corpus=='hellaswag':group=d['source_id']
            elif corpus=='arc_challenge':group=d['id']
            else:group=r['doc_hash']
            if group in seen_group or textsha in seen_text or textsha in seen_global:continue
            ids=tok.encode(text,add_special_tokens=False).ids
            if len(ids)<16:continue
            seen_group.add(group);seen_text.add(textsha)
            eligible.append({'corpus':corpus,'source_file':str(path),'doc_id':r['doc_id'],'source_doc_hash':r['doc_hash'],
                             'source_group':group,'field':field,'text':text,'text_sha256':textsha,
                             'original_token_count':len(ids),'input_ids':ids[:1024]})
        choice=rng.choice(len(eligible),32,replace=False)
        source_info.append({'corpus':corpus,'file':str(path),'sha256':sha(path),'rows':total,'eligible_unique_groups':len(eligible)})
        for index in choice:
            rec=eligible[int(index)];rec['sequence_index']=len(selected);seen_global.add(rec['text_sha256']);selected.append(rec)
    arrays={};lengths=[];pair_counts=[]
    for rec in selected:
        s=rec['sequence_index'];ids=np.array(rec['input_ids'],dtype=np.int64);n=len(ids)
        rngpair=np.random.Generator(np.random.PCG64(np.random.SeedSequence([42,s])))
        i,j=np.triu_indices(n,k=1);m=min(5000,len(i))
        take=np.arange(len(i)) if len(i)<=5000 else rngpair.choice(len(i),m,replace=False)
        pairs=np.stack([i[take],j[take]],axis=1)
        assert len(np.unique(pairs,axis=0))==m
        arrays[f'ids_{s:03}']=ids;arrays[f'pairs_{s:03}']=pairs
        rec['token_count']=n;rec['pair_count']=m;rec['input_ids_sha256']=hashlib.sha256(ids.tobytes()).hexdigest()
        rec['pairs_sha256']=hashlib.sha256(pairs.tobytes()).hexdigest()
        lengths.append(n);pair_counts.append(m)
    np.savez_compressed(root/'inputs_and_pairs.npz',**arrays)
    bootstrap_rng=np.random.default_rng(20261106)
    bootstrap=np.concatenate([bootstrap_rng.choice(np.arange(i*32,(i+1)*32),size=(2000,32),replace=True) for i in range(4)],axis=1)
    np.save(root/'document_bootstrap_indices.npy',bootstrap)
    with (root/'documents.jsonl').open('x',encoding='utf-8') as f:
        for rec in selected:f.write(json.dumps(rec,ensure_ascii=False)+'\n')
    metadata={'sources':source_info,'tokenizer':str(TOKENIZER),'tokenizer_sha256':sha(TOKENIZER),'tokenizers_version':tokenizers.__version__,
              'documents':128,'total_tokens':sum(lengths),'length_min':min(lengths),'length_median':float(np.median(lengths)),
              'length_max':max(lengths),'pairs_per_layer':sum(pair_counts),'pairs_per_model':sum(pair_counts)*16,
              'input_file_sha256':sha(root/'inputs_and_pairs.npz'),'elapsed_seconds':time.perf_counter()-t,
              'script_sha256':sha(__file__),'source_scores_used':False,'training_contamination_checked':False}
    with (root/'input_metadata.json').open('x',encoding='utf-8') as f:json.dump(metadata,f,indent=2)
    print(json.dumps(metadata,indent=2))


if __name__=='__main__':main()
