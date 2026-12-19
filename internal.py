"""Follow-up diagnostic at the dev-selected 4..7 window.
Read the bridge directly from the unmodified two-hop query. No extra single-hop
call at decision time. Include an earlier direct-patch control using hop1.
"""
import numpy as np
import torch
import torch.nn.functional as F
from tasks import MODEL, LABELS, examples, token_id
from transformers import AutoModelForImageTextToText, AutoTokenizer
from run import BATCH, OUT, STRENGTH, DAMPING


@torch.inference_mode()
def main():
    torch.cuda.set_per_process_memory_fraction(.25)
    assert torch.cuda.mem_get_info()[0]>20*2**30
    rows=list(examples())
    if all((OUT/f"internal_{i:04}.npz").exists() for i in range(0,len(rows),BATCH)):
        return
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModelForImageTextToText.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True).eval().cuda()
    lm=model.model.language_model
    W=model.lm_head.weight[[token_id(tok,k) for k in LABELS]].float()
    ix=torch.arange(BATCH,device="cuda")
    for first in range(0,len(rows),BATCH):
        file=OUT/f"internal_{first:04}.npz"
        if file.exists():
            continue
        group=rows[first:first+BATCH]
        ids=tok([r['query'] for r in group],add_special_tokens=False,return_tensors='pt').input_ids.cuda()
        city=torch.tensor([[token_id(tok,c) for c in r["cities"]] for r in group],device="cuda")
        src=(ids[:,None,:]==city[:,:,None]).int().argmax(-1)
        pos=torch.arange(ids.size(1),device="cuda")[None,:].expand(BATCH,-1)
        emb=lm.embed_tokens(ids)
        rope=lm.rotary_emb(emb,pos[None].expand(3,-1,-1))
        def block(x,a,b):
            for i in range(a,b):
                x=lm.layers[i](x,position_embeddings=rope,position_ids=pos,attention_mask=None,
                               past_key_values=None,use_cache=False)
            return x
        def patch(x,j):
            changed=x.clone()
            cur=x[:,-2].float()
            repl=F.normalize(x[ix,src[ix,j]].float(),dim=-1)*cur.norm(dim=-1,keepdim=True)
            changed[:,-2]=torch.lerp(cur,repl,STRENGTH).to(x.dtype)
            return changed
        def score(h,begin=8):
            return lm.norm(block(h,begin,24)[:,-1]).float() @ W.T
        h3=block(emb,0,4)
        h7=block(h3,4,8)
        # Four candidate cities are read from the facts in presentation order.
        readout=torch.einsum("bd,bkd->bk",lm.norm(h7[:,-2]).float(),model.lm_head.weight[city].float())
        internal=patch(h7,readout.argmax(1))
        replay=torch.lerp(internal.float(),block(internal,4,8).float(),DAMPING).to(h7.dtype)
        with np.load(OUT/f"batch_{first:04}.npz") as a:
            predicted=torch.tensor(a["hop1"].argmax(1),device="cuda")
            assert np.allclose(score(h7).cpu().numpy(),a['base'],atol=1e-4)
        out=dict(readout=readout,internal7=score(internal),internal_loop7=score(replay),
                 early3=score(patch(h3,predicted),4))
        assert all(torch.isfinite(v).all() for v in out.values())
        with file.with_suffix('.tmp').open("wb") as handle:
            np.savez(handle,**{k:v.cpu().numpy() for k,v in out.items()})
        file.with_suffix('.tmp').replace(file)
        if first%512==0:
            print("Internal",first+BATCH)
    print("Internal complete")


if __name__=="__main__":
    main()
