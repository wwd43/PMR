"""Recover Top-2 sets from saved native pi and analyze real within-text pairs."""
import argparse
import csv
from datetime import datetime, timezone, timedelta
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

FILTERS=('all','different_id','different_id_gap32')
METRICS=('exact_rate','any_shared_rate','overlap_fraction','baseline_exact_rate',
         'baseline_any_shared_rate','baseline_overlap_fraction','exact_enrichment',
         'any_shared_enrichment','overlap_enrichment','certified_fraction')


def dump(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def summarize(base,take,valid,common,lower,upper,cert,bexact,bany):
    use=take&valid;n=int(use.sum());total=int(take.sum())
    same=int((common[use]==2).sum());shared=int((common[use]>=1).sum())
    exact=same/n if n else None;anyrate=shared/n if n else None
    eb=float(bexact[use].mean()) if n else None;ab=float(bany[use].mean()) if n else None
    return dict(**base,pairs_total=total,pairs_resolved=n,pairs_ambiguous=total-n,
        same_set_pairs=same,one_shared_pairs=shared-same,disjoint_pairs=n-shared,
        exact_rate=exact,any_shared_rate=anyrate,overlap_fraction=(exact+anyrate)/2 if n else None,
        baseline_exact_rate=eb,baseline_any_shared_rate=ab,baseline_overlap_fraction=(eb+ab)/2 if n else None,
        exact_enrichment=exact-eb if n else None,any_shared_enrichment=anyrate-ab if n else None,
        overlap_enrichment=(exact+anyrate-eb-ab)/2 if n else None,
        certified_pairs=int(cert[use].sum()),certified_fraction=float(cert[use].mean()) if n else None,
        certified_changed_pairs=int((cert[use]&(common[use]!=2)).sum()),
        all_pair_exact_lower=float((lower[take]==2).mean()) if total else None,
        all_pair_exact_upper=float((upper[take]==2).mean()) if total else None,
        all_pair_any_lower=float((lower[take]>=1).mean()) if total else None,
        all_pair_any_upper=float((upper[take]>=1).mean()) if total else None)


def interval(values,boot):
    v=np.array([np.nan if x is None else x for x in values],dtype=float)
    n=np.isfinite(v).sum()
    if not n:return dict(estimate=None,ci_low=None,ci_high=None,documents=0)
    r=v[boot];counts=np.isfinite(r).sum(1)
    rep=np.divide(np.nansum(r,axis=1),counts,out=np.full(counts.shape,np.nan),where=counts>0)
    return dict(estimate=float(np.nanmean(v)),ci_low=float(np.nanquantile(rep,.025)),
                ci_high=float(np.nanquantile(rep,.975)),documents=int(n))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True);a=parser.parse_args()
    root=a.out.resolve();root.mkdir(parents=True,exist_ok=False);source=a.source.resolve()
    start=time.perf_counter();torch.set_num_threads(4)
    plan=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        status='Within-text routing consistency analysis',
        inputs='Existing 128 texts, the supplied PMR-V3 checkpoint, all 16 layers; no new inference',
        pairing='Exhaustive distinct unordered positions within the same text/layer/checkpoint/B',
        primary='dq<0.1; equal-document exact Top-2 set rate, at-least-one shared rate, and intersection/2',
        sensitivity_dq=[.01,.05,.1],sensitivity_dpi=[.01,.02,.05,.1],filters=FILTERS,
        baseline='Exact mean over all eligible pairs in the same document, layer, token-ID equality and position-gap stratum; conditional groups weight those cell means by their own counts. Includes queried pairs; no random response/permutation or IID significance test.',
        gap_strata=['1-3','4-15','16-31','32-63','64-127','128+'],
        ties='Exclude ambiguous cutoff ties from point estimates; include them with conservative per-pair set-choice bounds; never silently break a tie.',
        margin_certificate='2*max_e|pi_i[e]-pi_j[e]| < max(m_i,m_j), m=pi_(2)-pi_(3); sufficient via either endpoint',
        uncertainty='Reuse 2000 source-stratified whole-document bootstrap indices; paired enrichment uses the same document and same resample.',
        examples='Minimum dq and minimum dpi among changed and disjoint resolved pairs with dq<0.1; descriptive counterexamples only')
    dump(root/'ANALYSIS_PLAN.json',plan)
    docs=[json.loads(s) for s in (source/'documents.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [d['sequence_index'] for d in docs]==list(range(128))
    boot=np.load(source/'document_bootstrap_indices.npy');assert boot.shape==(2000,128)
    corpora=[d['corpus'] for d in docs];corpus_names=list(dict.fromkeys(corpora))
    manifest={};conditions=[];layer_primary=[];bins=[];layer_bins=[];margins=[];tie_records=[];checks=[];examples={};metadata={}
    def record(p):manifest[str(p.resolve())]=sha(p)
    for name in ('documents.jsonl','input_metadata.json','document_bootstrap_indices.npy'):record(source/name)
    for model in ('v3',):
        dest=root/model;dest.mkdir();selected_dir=dest/'recovered_top2';selected_dir.mkdir()
        cap=json.loads((source/model/'capture_metadata.json').read_text(encoding='utf-8'));record(source/model/'capture_metadata.json')
        assert cap['same_B_all_documents'] and cap['hook_check']['bitwise_equal']
        assert cap['config']['num_experts_per_tok']==2
        hosts=[Path(k) for k in cap['source_sha256'] if k.endswith('modeling.py')]
        for host in hosts:
            assert sha(host)==cap['source_sha256'][str(host)];record(host)
        B=np.load(source/model/'kernel.npz')['B'].astype(np.float64);record(source/model/'kernel.npz')
        all_common=[];all_lower=[];all_upper=[];all_cert=[];all_seq=[];all_i=[];all_j=[]
        total_tokens=0;cutoff_ties=0;min_gap=1.;maximum_residual=0.;pair_count=0
        for doc in docs:
            seq=doc['sequence_index'];path=source/model/'observations'/f'seq_{seq:03}.npz';record(path)
            z=np.load(path);pi32=z['pi'];q=z['q'].astype(np.float64);pi=pi32.astype(np.float64);ids=z['input_ids'];n=len(ids)
            assert z['valid_mask'].all() and pi32.dtype==z['q'].dtype==np.float32
            assert np.array_equal(ids,np.array(doc['input_ids'])) and np.isfinite(pi).all()
            residual=float(np.abs(pi-q@B).max());assert residual<2e-6;maximum_residual=max(maximum_residual,residual)
            # Execute the native host selection operation on the preserved FP32 tensor.
            # CPU membership is backend-independent whenever the 2/3 cutoff is strict.
            selected=torch.topk(torch.from_numpy(pi32),2,dim=-1).indices.numpy()
            selected=np.sort(selected,axis=-1)
            ranked=np.sort(pi,axis=-1);gap=ranked[:,:,-2]-ranked[:,:,-3];unique=gap>0
            np_selected=np.sort(np.argsort(pi,axis=-1)[:,:,-2:],axis=-1)
            assert np.array_equal(selected[unique],np_selected[unique])
            E=pi.shape[-1];setmask=np.bitwise_or(1<<selected[:,:,0],1<<selected[:,:,1])
            pop=np.array([k.bit_count() for k in range(1<<E)],dtype=np.int8)
            alternatives={}
            for layer,pos in np.argwhere(~unique):
                cutoff=ranked[layer,pos,-2];higher=np.flatnonzero(pi[layer,pos]>cutoff).tolist()
                tied=np.flatnonzero(pi[layer,pos]==cutoff).tolist()
                choices=[sorted(higher+list(c)) for c in itertools.combinations(tied,2-len(higher))]
                alternatives[(int(layer),int(pos))]=[sum(1<<e for e in choice) for choice in choices]
                tie_records.append(dict(model=model,sequence=seq,layer=int(layer+1),position=int(pos),
                    expert_ids_zero_based=True,possible_sets=choices,pi=pi[layer,pos].tolist()))
            saved_selected=selected.copy();saved_selected[~unique]=-1
            np.savez_compressed(selected_dir/f'seq_{seq:03}.npz',selected_experts=saved_selected.astype(np.int8),
                selection_unique=unique,cutoff_margin=gap,input_ids=ids,positions=z['positions'])
            i,j=np.triu_indices(n,1);N=len(i);pair_count+=16*N
            dq=.5*np.abs(q[:,i]-q[:,j]).sum(-1)
            dpi=.5*np.abs(pi[:,i]-pi[:,j]).sum(-1)
            linf=np.abs(pi[:,i]-pi[:,j]).max(-1)
            common=pop[setmask[:,i]&setmask[:,j]];valid=unique[:,i]&unique[:,j]
            lower=common.copy();upper=common.copy()
            for layer,pair in np.argwhere(~valid):
                aa=alternatives.get((int(layer),int(i[pair])),[int(setmask[layer,i[pair]])])
                bb=alternatives.get((int(layer),int(j[pair])),[int(setmask[layer,j[pair]])])
                possibilities=[int(pop[x&y]) for x in aa for y in bb]
                lower[layer,pair]=min(possibilities);upper[layer,pair]=max(possibilities)
            common[~valid]=-1
            maxgap=np.maximum(gap[:,i],gap[:,j]);cert=valid & (2*linf<maxgap)
            assert not (cert&(common!=2)).any()
            strata=2*np.searchsorted([4,16,32,64,128],j-i,side='right')+(ids[i]==ids[j])
            # searchsorted uses the five lower boundaries: 1-3,4-15,...,128+.
            distinct=ids[i]!=ids[j]
            filter_masks=dict(all=np.ones(N,dtype=bool),different_id=distinct,different_id_gap32=distinct&((j-i)>=32))
            specs=[('all_pairs',np.ones(dq.shape,dtype=bool))]
            specs += [(f'dq_lt_{t:g}',dq<t) for t in (.01,.05,.1)]
            specs += [(f'dpi_lt_{t:g}',dpi<t) for t in (.01,.02,.05,.1)]
            for filt,keep in filter_masks.items():
                be=np.zeros(dq.shape);ba=np.zeros(dq.shape)
                for l in range(16):
                    eligible=keep&valid[l];cell_n=np.bincount(strata[eligible],minlength=12)
                    cell_e=np.bincount(strata[eligible],weights=(common[l,eligible]==2),minlength=12)
                    cell_a=np.bincount(strata[eligible],weights=(common[l,eligible]>=1),minlength=12)
                    e=np.divide(cell_e,cell_n,out=np.zeros(12),where=cell_n>0)
                    b=np.divide(cell_a,cell_n,out=np.zeros(12),where=cell_n>0)
                    be[l]=e[strata];ba[l]=b[strata]
                for name,selection in specs:
                    take=selection&keep[None,:]
                    base=dict(model=model,sequence=seq,corpus=doc['corpus'],pair_filter=filt,condition=name)
                    row=summarize(base,take,valid,common,lower,upper,cert,be,ba);conditions.append(row)
                    if name=='all_pairs' and row['pairs_resolved']:
                        assert abs(row['exact_rate']-row['baseline_exact_rate'])<1e-12
                        assert abs(row['any_shared_rate']-row['baseline_any_shared_rate'])<1e-12
                    if name in ('all_pairs','dq_lt_0.1'):
                        for l in range(16):
                            layer_primary.append(summarize(dict(**base,layer=l+1),take[l],valid[l],common[l],lower[l],upper[l],cert[l],be[l],ba[l]))
                if filt=='all':
                    for axis,dist in [('q',dq),('pi',dpi)]:
                        for region,edges in [('global',np.linspace(0,1,11)),('local',np.linspace(0,.1,11))]:
                            for b,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
                                take=(dist>=lo)&(dist<hi)
                                if region=='global' and b==9:take=(dist>=lo)&(dist<=hi)
                                base=dict(model=model,sequence=seq,corpus=doc['corpus'],axis=axis,region=region,bin=b,left=lo,right=hi,center=(lo+hi)/2)
                                bins.append(summarize(base,take,valid,common,lower,upper,cert,be,ba))
                                if axis=='q' and region=='local':
                                    for l in range(16):
                                        layer_bins.append(summarize(dict(**base,layer=l+1),take[l],valid[l],common[l],lower[l],upper[l],cert[l],be[l],ba[l]))
            for group,take in [('all_pairs',valid),('dq_lt_0.1',valid&(dq<.1)),('dpi_lt_0.01',valid&(dpi<.01))]:
                for status,mask in [('certified',take&cert),('uncertified',take&~cert)]:
                    count=int(mask.sum());changed=int((common[mask]!=2).sum())
                    margins.append(dict(model=model,sequence=seq,corpus=doc['corpus'],condition=group,
                        margin_status=status,pairs=count,changed_pairs=changed,
                        exact_rate=1-changed/count if count else None))
            for outcome in ('changed','disjoint'):
                candidate=valid&(dq<.1)&((common!=2) if outcome=='changed' else (common==0))
                for measure,dist in [('dq',dq),('dpi',dpi)]:
                    if not candidate.any():continue
                    flat=int(np.argmin(np.where(candidate,dist,np.inf)));l,k=np.unravel_index(flat,dist.shape)
                    key=f'{model}_{outcome}_min_{measure}'
                    if key not in examples or float(dist[l,k])<examples[key]['selection_value']:
                        ii,jj=int(i[k]),int(j[k])
                        examples[key]=dict(model=model,selection_rule=f'{outcome}: minimum {measure} among resolved pairs with dq<0.1',
                            selection_value=float(dist[l,k]),sequence=seq,corpus=doc['corpus'],layer=int(l+1),
                            positions=[ii,jj],token_ids=[int(ids[ii]),int(ids[jj])],d_q=float(dq[l,k]),d_pi=float(dpi[l,k]),
                            l_infinity=float(linf[l,k]),cutoff_margins=[float(gap[l,ii]),float(gap[l,jj])],
                            selected_experts_zero_based=[selected[l,ii].tolist(),selected[l,jj].tolist()],
                            overlap_count=int(common[l,k]),q_i=q[l,ii].tolist(),q_j=q[l,jj].tolist(),
                            pi_i=pi[l,ii].tolist(),pi_j=pi[l,jj].tolist())
            all_common.append(common);all_lower.append(lower);all_upper.append(upper);all_cert.append(cert)
            all_seq.extend([seq]*N);all_i.extend(i);all_j.extend(j)
            total_tokens+=unique.size;cutoff_ties+=int((~unique).sum());min_gap=min(min_gap,float(gap.min()))
            checks.append(dict(model=model,sequence=seq,valid_tokens=n,token_layer_observations=unique.size,
                cutoff_ties=int((~unique).sum()),ambiguous_pair_observations=int((~valid).sum()),
                pi_qB_max_abs=residual,torch_numpy_set_agreement=True,certificate_violations=int((cert&(common!=2)).sum())))
        assert pair_count>0
        np.savez_compressed(dest/'pair_diagnostics.npz',sequence_index=np.array(all_seq,dtype=np.int16),
            position_i=np.array(all_i,dtype=np.int16),position_j=np.array(all_j,dtype=np.int16),
            common_expert_count=np.concatenate(all_common,axis=1),
            common_count_lower=np.concatenate(all_lower,axis=1),common_count_upper=np.concatenate(all_upper,axis=1),
            margin_certified=np.concatenate(all_cert,axis=1))
        metadata[model]=dict(checkpoint=cap['checkpoint'],weight_sha256=cap['weight_sha256'],experts=int(E),
            token_layer_observations=total_tokens,cutoff_ties=cutoff_ties,min_cutoff_gap=min_gap,
            exhaustive_pair_observations=pair_count,pi_qB_max_abs=maximum_residual,
            interpretation='Top-2 memberships reconstructed from recorded native FP32 probabilities; no new forward pass. Ambiguous ties are marked, not assumed.')
        print(model,json.dumps(metadata[model],ensure_ascii=False),flush=True)
    intervals=[]
    for model in ('v3',):
        for filt in FILTERS:
            for condition in [x[0] for x in specs]:
                rr=[r for r in conditions if (r['model'],r['pair_filter'],r['condition'])==(model,filt,condition)]
                assert [r['sequence'] for r in rr]==list(range(128))
                for group in ['all',*corpus_names]:
                    ids=np.arange(128) if group=='all' else np.array([i for i,c in enumerate(corpora) if c==group])
                    chosen=boot if group=='all' else boot[:,ids]
                    for metric in METRICS:
                        values=[r[metric] for r in rr]
                        full=interval(values,chosen)
                        full['estimate']=float(np.mean([values[i] for i in ids if values[i] is not None])) if any(values[i] is not None for i in ids) else None
                        full['documents']=sum(values[i] is not None for i in ids)
                        intervals.append(dict(model=model,pair_filter=filt,condition=condition,group=group,metric=metric,
                            **full,pairs_resolved=sum(rr[i]['pairs_resolved'] for i in ids),
                            pairs_ambiguous=sum(rr[i]['pairs_ambiguous'] for i in ids)))
    bin_summary=[]
    for model in ('v3',):
        for axis in ('q','pi'):
            for region in ('global','local'):
                for b in range(10):
                    rr=[r for r in bins if (r['model'],r['axis'],r['region'],r['bin'])==(model,axis,region,b)]
                    assert len(rr)==128
                    for metric in ('exact_rate','any_shared_rate','overlap_fraction','baseline_exact_rate','baseline_any_shared_rate','baseline_overlap_fraction'):
                        bin_summary.append(dict(model=model,axis=axis,region=region,bin=b,left=rr[0]['left'],right=rr[0]['right'],center=rr[0]['center'],metric=metric,
                            **interval([r[metric] for r in rr],boot),pairs_resolved=sum(r['pairs_resolved'] for r in rr),
                            pairs_ambiguous=sum(r['pairs_ambiguous'] for r in rr)))
    layer_summary=[]
    for model in ('v3',):
        for filt in FILTERS:
            for condition in ('all_pairs','dq_lt_0.1'):
                for l in range(1,17):
                    rr=[r for r in layer_primary if (r['model'],r['pair_filter'],r['condition'],r['layer'])==(model,filt,condition,l)]
                    for metric in ('exact_rate','any_shared_rate','overlap_fraction','baseline_exact_rate','exact_enrichment'):
                        layer_summary.append(dict(model=model,pair_filter=filt,condition=condition,layer=l,metric=metric,
                            **interval([r[metric] for r in rr],boot),pairs_resolved=sum(r['pairs_resolved'] for r in rr)))
    for filename,rows in [('document_conditions',conditions),('document_layer_primary',layer_primary),
        ('document_bins',bins),('document_layer_local_bins',layer_bins),('summary_intervals',intervals),
        ('bin_summary',bin_summary),('layer_summary',layer_summary),('margin_conditions',margins),('consistency_checks',checks)]:
        write_csv(root/f'{filename}.csv',rows)
    dump(root/'ambiguous_tokens.json',tie_records);dump(root/'counterexamples.json',examples)
    dump(root/'source_manifest.json',manifest)
    dump(root/'metadata.json',dict(models=metadata,total_seconds=time.perf_counter()-start,
        command=[sys.executable,*sys.argv],script_sha256=sha(Path(__file__)),numpy=np.__version__,torch=torch.__version__,
        original_precision='FP32 pi, q, B',distance_precision='FP64; no reconstructed pi, no renormalization',
        no_model_loaded=True,no_new_forward=True,no_training=True,no_archive_writes=True,
        primary_aggregation='within-document retained layer/pair mean, then equal-document mean',
        baseline='Same text/layer/token-ID-equality/position-gap strata; exact expectation over eligible observed pairs',
        tie_bounds='Conservative per-pair possibilities; sums do not require the same tied token to take one choice across pairs, so bounds may be loose',
        uncertainty='2000 source-stratified whole-document bootstrap, dependent token pairs kept together; descriptive, not causal',
        post_hoc=True))
    for model in ('v3',):
        print('PRIMARY',model,json.dumps([r for r in intervals if r['model']==model and r['pair_filter']=='all' and r['condition']=='dq_lt_0.1' and r['group']=='all'],ensure_ascii=False),flush=True)


if __name__=='__main__':main()
