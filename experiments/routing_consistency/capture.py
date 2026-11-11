"""Collect actual q/B/pi from one immutable model on the fixed expanded inputs."""
import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import sys
import time
sys.dont_write_bytecode=True
import numpy as np
import torch



def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def tdigest(t):return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--checkpoint',type=Path,required=True);args=parser.parse_args();args.model='v3'
    start=time.perf_counter();started=datetime.now(timezone(timedelta(hours=8))).isoformat()
    root=args.run_dir.resolve();out=root/args.model;out.mkdir(exist_ok=False);(out/'observations').mkdir()
    docs=[json.loads(line) for line in (root/'documents.jsonl').open(encoding='utf-8')]
    imeta=json.loads((root/'input_metadata.json').read_text());assert sha(root/'inputs_and_pairs.npz')==imeta['input_file_sha256']
    inputs=np.load(root/'inputs_and_pairs.npz');torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest');torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.is_available()
    cp=args.checkpoint.resolve()
    source=Path(__file__).resolve().parents[2]/'code/pmr_v3'
    source_hashes={str(p):sha(p) for folder in ('model','cpt_model') for p in (source/folder).glob('*.py')}
    weight_sha=sha(cp/'pytorch_model.bin')
    sys.path.insert(0,str(source))
    from cpt_model import config_from_json_file,model_for_config
    config=config_from_json_file(str(cp/'config.json'));constructor=model_for_config
    for path,expected in source_hashes.items():assert sha(path)==expected,path
    watched=[*source_hashes, str(cp/'pytorch_model.bin'),str(cp/'config.json')]
    before={x:[Path(x).stat().st_size,Path(x).stat().st_mtime_ns] for x in watched}
    load_start=time.perf_counter()
    model=constructor(config).to(dtype=torch.bfloat16)
    state=torch.load(cp/'pytorch_model.bin',map_location='cpu',weights_only=True,mmap=True)
    dtypes=dict(Counter(str(v.dtype) for v in state.values()))
    loaded=model.load_state_dict(state,strict=True);assert not loaded.missing_keys and not loaded.unexpected_keys
    for name,value in model.state_dict().items():
        assert value.dtype==state[name].dtype and torch.equal(value,state[name]),name
    del state
    model.to('cuda').eval();routers=tuple(model._cpt_routers());assert len(routers)==16
    snapshot=[{k:v.detach().cpu().clone() for k,v in r.state_dict().items()} for r in routers]
    versions={k:p._version for k,p in model.named_parameters()}
    def check_state():
        for r,snap in zip(routers,snapshot):
            assert all(torch.equal(v.detach().cpu(),snap[k]) for k,v in r.state_dict().items())
        assert versions=={k:p._version for k,p in model.named_parameters()}
    torch.cuda.synchronize();load_seconds=time.perf_counter()-load_start;torch.cuda.reset_peak_memory_stats()
    ids0=torch.from_numpy(inputs['ids_000'].copy()).unsqueeze(0).to('cuda')
    baseline_start=time.perf_counter()
    with torch.no_grad():
        result=model(ids0,attention_mask=torch.ones_like(ids0,dtype=torch.bool));reference=result['logits'].detach().cpu().clone()
        model.abort_cpt_transaction(result['cpt_transaction']);del result
    torch.cuda.synchronize();reference_seconds=time.perf_counter()-baseline_start;check_state()
    records=[{'q':[],'pi':[],'B':[]} for r in routers];handles=[];originals=[]
    for r,c in zip(routers,records):
        route,kernel=r._route_chunk,r.expert_kernel;originals.append((r,route,kernel))
        def wrap_route(*a,_orig=route,_rec=c,**kw):
            result=_orig(*a,**kw);_rec['q'].append(result[0].detach().clone());return result
        def wrap_kernel(*a,_orig=kernel,_rec=c,**kw):
            result=_orig(*a,**kw);_rec['B'].append(result.detach().clone());return result
        def post(module,a,kw,result,_rec=c):_rec['pi'].append(result.probabilities.detach().clone())
        r._route_chunk=wrap_route;r.expert_kernel=wrap_kernel
        handles.append(r.register_forward_hook(post,with_kwargs=True))
    capture_start=time.perf_counter();timings=[];B=None;hook_check=None
    try:
        for doc in docs:
            t=time.perf_counter();s=doc['sequence_index'];ids=torch.from_numpy(inputs[f'ids_{s:03}'].copy()).unsqueeze(0).to('cuda')
            for c in records:
                for key in c:c[key].clear()
            with torch.no_grad():
                result=model(ids,attention_mask=torch.ones_like(ids,dtype=torch.bool));model.abort_cpt_transaction(result['cpt_transaction'])
                if s==0:
                    hooked=result['logits'].detach().cpu();hook_check={'sequence_index':0,'shape':list(hooked.shape),'bitwise_equal':torch.equal(hooked,reference),
                        'max_abs_logit_difference':float((hooked.float()-reference.float()).abs().max()),'reference_sha256':tdigest(reference),'hooked_sha256':tdigest(hooked)}
                    assert hook_check['bitwise_equal'],hook_check
                    del reference,hooked
                del result
            torch.cuda.synchronize()
            q=[];pi=[];bs=[]
            for c in records:
                assert len(c['B'])==len(c['pi'])==1
                qt=torch.cat(c['q'],dim=1).cpu()[0];pt=c['pi'][0].cpu()[0];bt=c['B'][0].cpu()
                assert qt.dtype==pt.dtype==bt.dtype==torch.float32
                assert qt.shape[0]==pt.shape[0]==doc['token_count']
                q.append(qt.numpy());pi.append(pt.numpy());bs.append(bt.numpy())
            b=np.stack(bs)
            if B is None:B=b
            else:assert np.array_equal(b,B),'B changed across documents'
            check_state()
            np.savez_compressed(out/'observations'/f'seq_{s:03}.npz',q=np.stack(q),pi=np.stack(pi),sequence_index=s,
                                input_ids=ids.cpu().numpy()[0],valid_mask=np.ones(doc['token_count'],bool),positions=np.arange(doc['token_count']))
            timings.append(time.perf_counter()-t)
            if s%16==15:print(f"{args.model}: {s+1}/128 texts captured; {time.perf_counter()-capture_start:.1f}s",flush=True)
    finally:
        for h in handles:h.remove()
        for r,route,kernel in originals:r._route_chunk=route;r.expert_kernel=kernel
    np.savez_compressed(out/'kernel.npz',B=B,C=np.stack([(r.energy-r.energy.mean(-1,keepdim=True)).detach().cpu().numpy() for r in routers]),
                        congestion_price=np.stack([r.congestion_price.detach().cpu().numpy() for r in routers]))
    for x,stat in before.items():assert [Path(x).stat().st_size,Path(x).stat().st_mtime_ns]==stat,x
    metadata={'model':args.model,'checkpoint':str(cp),'weight_sha256':weight_sha,'weight_hash_basis':'SHA-256 of the supplied checkpoint',
              'config':json.loads((cp/'config.json').read_text()),'config_sha256':sha(cp/'config.json'),'source_root':str(source),'source_sha256':source_hashes,
              'strict_load':True,'all_loaded_values_and_dtypes_equal_checkpoint':True,'checkpoint_dtypes':dtypes,'documents':len(docs),'forward_count':len(docs)+1,
              'input_sha256':sha(root/'inputs_and_pairs.npz'),'same_B_all_documents':True,'persistent_router_state_and_parameters_unchanged':True,'hook_check':hook_check,
              'conditions':{'batch':1,'mode':'eval','no_grad':True,'router_dtype':'FP32','backbone_dtype':'BF16','TF32':False,
                            'q':'final actual _route_chunk return after corrector','pi':'actual native output before Top-2','B':'actual native expert_kernel return',
                            'state':'native causal updates/reset per document; transactions aborted'},
              'torch':torch.__version__,'python':sys.version,'gpu':torch.cuda.get_device_name(),'peak_allocated_GiB':torch.cuda.max_memory_allocated()/2**30,
              'started_at_Asia_Shanghai':started,'finished_at_Asia_Shanghai':datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'load_seconds':load_seconds,'unhooked_reference_seconds':reference_seconds,'per_document_capture_seconds':timings,
              'total_seconds':time.perf_counter()-start,'archive_files_unchanged_size_mtime':True,'script_sha256':sha(__file__),'command':[sys.executable,*sys.argv]}
    with (out/'capture_metadata.json').open('x',encoding='utf-8') as f:json.dump(metadata,f,indent=2,ensure_ascii=False)
    print(json.dumps({'model':args.model,'seconds':metadata['total_seconds'],'hook_check':hook_check,'peak_allocated_GiB':metadata['peak_allocated_GiB']},indent=2),flush=True)


if __name__=='__main__':main()
