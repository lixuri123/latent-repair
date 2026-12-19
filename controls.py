"""Explicit decomposition and equal-displacement random controls."""
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageTextToText, AutoTokenizer
from tasks import MODEL, SEED, examples, token_id, LABELS
from run import BATCH, ENDS, OUT, STRENGTH, DAMPING, save


@torch.inference_mode()
def main():
    if (OUT/"controls_done.json").exists() and all((OUT/f"ctrl_{i:04}.npz").exists() for i in range(0,len(list(examples())),BATCH)):
        return
    torch.cuda.set_per_process_memory_fraction(.25)
    assert torch.cuda.mem_get_info()[0] > 20*2**30
    t0 = time.monotonic()
    rows = list(examples())
    tok = AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(MODEL,dtype=torch.bfloat16,local_files_only=True)
    model.eval().cuda()
    lm = model.model.language_model
    weights = model.lm_head.weight[[token_id(tok,s) for s in LABELS]].float()
    ix = torch.arange(BATCH,device='cuda')
    checks = 0
    for first in range(0,len(rows),BATCH):
        file = OUT/f"ctrl_{first:04}.npz"
        if file.exists():
            continue
        with np.load(OUT/f"batch_{first:04}.npz") as a:
            p = a["hop1"].argmax(1)
            truth = a["bridge"]
            ref = a["hop2"]
            baseline = a["base"]
        group = rows[first:first+BATCH]
        def ids(strings):
            return tok(strings,add_special_tokens=False,return_tensors="pt").input_ids.cuda()
        q2 = [r['hop2'].rsplit(' ',2)[0]+' '+r['cities'][j]+' is' for r,j in zip(group,p)]
        logits = lm(input_ids=ids(q2),use_cache=False).last_hidden_state[:,-1].float() @ weights.T
        same = p==truth
        assert np.allclose(logits.cpu().numpy()[same],ref[same],atol=1e-4)
        checks += int(same.sum())
        data = dict(explicit=logits)
        query = ids([r['query'] for r in group])
        cities = torch.tensor([token_id(tok,r['bridge']) for r in group],device="cuda")
        src = (query==cities[:,None]).int().argmax(-1)
        h = lm.embed_tokens(query)
        pos = torch.arange(query.size(1),device="cuda")[None,:].expand(BATCH,-1)
        rope = lm.rotary_emb(h,pos[None].expand(3,-1,-1))
        def block(x,a,b):
            for i in range(a,b):
                x = lm.layers[i](x,position_embeddings=rope,position_ids=pos,attention_mask=None,
                                 past_key_values=None,use_cache=False)
            return x
        def finish(x,end):
            return lm.norm(block(x,end+1,24)[:,-1]).float() @ weights.T
        prev = 0
        for end in ENDS:
            h = block(h,prev,end+1)
            prev = end+1
            v = h[ix,src].float()
            cur = h[:,-2].float()
            d = (F.normalize(v,dim=-1)*cur.norm(dim=-1,keepdim=True)-cur)*STRENGTH
            gen = torch.Generator(device="cuda").manual_seed(SEED+first*32+end)
            noise = F.normalize(torch.randn(cur.shape,device='cuda',generator=gen),dim=-1)
            changed = h.clone()
            changed[:,-2] = (cur + noise*d.norm(dim=-1,keepdim=True)).to(h.dtype)
            data[f"noise{end}"] = finish(changed,end)
            replay = block(changed,end-3,end+1)
            data[f"noise_loop{end}"] = finish(torch.lerp(changed.float(),replay.float(),DAMPING).to(h.dtype),end)
        assert np.allclose(finish(h,end).cpu().numpy(),baseline,atol=1e-4)
        arrays = {k:v.cpu().numpy() for k,v in data.items()}
        assert all(np.isfinite(a).all() for a in arrays.values())
        with file.with_suffix(".tmp").open("wb") as handle:
            np.savez(handle,**arrays)
        file.with_suffix(".tmp").replace(file)
        if first%512==0:
            print("Controls",first+BATCH,"elapsed",round(time.monotonic()-t0,1))
    save("controls_done.json",dict(seconds=time.monotonic()-t0, replay_checks_this_run=checks))
    print("Controls complete")


if __name__ == "__main__":
    main()
