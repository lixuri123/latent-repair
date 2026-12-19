"""Offline Qwen pilot. Each completed batch is committed atomically."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForImageTextToText, AutoTokenizer
from tasks import ROOT, MODEL, SEED, LABELS, examples, token_id, validate

OUT = ROOT / "runs/pilot"
BATCH = 32
ENDS = (7, 11, 15)
STRENGTH = .5
DAMPING = .5


def save(name, obj):
    f = OUT/name
    temp = f.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2))
    temp.replace(f)


def source_hash():
    return hashlib.sha256(Path(__file__).read_bytes() + (ROOT/"tasks.py").read_bytes()).hexdigest()


@torch.inference_mode()
def main():
    start = time.monotonic()
    OUT.mkdir(parents=True, exist_ok=True)
    code = source_hash()
    rows = list(examples())
    validate(rows)
    if (OUT/"meta.json").exists():
        previous = json.loads((OUT/"meta.json").read_text())
        assert previous["hash"] == code and previous["model"] == str(MODEL.resolve()), "Use a fresh output directory"
    torch.cuda.set_per_process_memory_fraction(.25)
    assert torch.cuda.mem_get_info()[0] > 20 * 2**30, "insufficient free GPU memory"
    meta = dict(hash=code, model=str(MODEL.resolve()), seed=SEED, batch=BATCH, ends=ENDS,
                strength=STRENGTH, damping=DAMPING, torch=torch.__version__, transformers=transformers.__version__,
                gpu=torch.cuda.get_device_name(), uuid=os.environ.get('CUDA_VISIBLE_DEVICES'), total=len(rows))
    save("meta.json", meta)
    print(meta)
    save("tasks.json",rows)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model, info = AutoModelForImageTextToText.from_pretrained(
        MODEL, local_files_only=True, dtype=torch.bfloat16, output_loading_info=True)
    assert not info.get("missing_keys") and not info.get("mismatched_keys")
    model.eval().cuda()
    lm = model.model.language_model
    assert len(lm.layers) == 24
    labels = torch.tensor([token_id(tok,w) for w in LABELS], device="cuda")
    label_w = model.lm_head.weight[labels].float()
    ix = torch.arange(BATCH, device="cuda")
    checked = set()
    for first in range(0,len(rows),BATCH):
        file = OUT / f"batch_{first:04}.npz"
        if file.exists():
            continue
        group = rows[first:first+BATCH]
        assert len({r['split'] for r in group}) == 1
        def ids(key):
            return tok([r[key] for r in group], add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        cities = torch.tensor([[token_id(tok,c) for c in r["cities"]] for r in group],device="cuda")
        def indices(key):
            return torch.tensor([r[key] for r in group], device="cuda")
        truth = indices("who")
        y = torch.tensor([LABELS.index(r["answer"]) for r in group], device="cuda")
        def single(key):
            return lm(input_ids=ids(key),use_cache=False).last_hidden_state[:,-1]
        hop1 = torch.einsum("bd,bkd->bk",single("hop1").float(),model.lm_head.weight[cities].float())
        hop2 = single("hop2").float() @ label_w.T
        pred = hop1.argmax(-1)
        data = dict(y=y, bridge=truth, hop1=hop1, hop2=hop2)
        query = ids("query")
        # First occurrences are the four person->city facts, before any code fact.
        matches = query[:,None,:] == cities[:,:,None]
        assert (matches.sum(-1)==2).all()
        src = matches.int().argmax(-1)
        assert (src < (query==labels[0]).int().argmax(-1)[:,None]).all()
        seq = query.size(1)
        pos = torch.arange(seq, device="cuda")[None,:].expand(BATCH,-1)
        x = lm.embed_tokens(query)
        rope = lm.rotary_emb(x, pos[None].expand(3,-1,-1))
        def block(h, begin, end):
            for i in range(begin,end):
                h = lm.layers[i](h,position_embeddings=rope,position_ids=pos,attention_mask=None,
                                 past_key_values=None,use_cache=False)
            return h
        def scores(h):
            return lm.norm(h[:,-1]).float() @ label_w.T
        states = {}
        for i in range(24):
            x = block(x,i,i+1)
            if i in ENDS:
                states[i] = x
                data[f"h{i}"] = x[:,-1].half()
            if i in (3,19,23):
                data[f"h{i}"] = x[:,-1].half()
        data["base"] = scores(x)
        if seq not in checked:
            ref = lm(input_ids=query, use_cache=False).last_hidden_state[:,-1]
            diff = (lm.norm(x[:,-1])-ref).abs().max().item()
            print("Native forward max difference", seq,diff)
            assert diff == 0
            checked.add(seq)
        for end,original in states.items():
            def run(h):
                return scores(block(h,end+1,24))
            def repeat(h):
                # Repeat four layers without carrying recurrent caches or advancing positions.
                replay = block(h,end-3,end+1)
                return torch.lerp(h.float(),replay.float(),DAMPING).to(h.dtype)
            def patch(pick):
                changed = original.clone()
                # At the end of the query subject, one token before the answer predictor.
                v = original[ix,src[ix,pick]].float()
                cur = original[:,-2].float()
                v = F.normalize(v,dim=-1)*cur.norm(dim=-1,keepdim=True)
                changed[:,-2] = torch.lerp(cur,v,STRENGTH).to(original.dtype)
                return changed
            data[f"loop{end}"] = run(repeat(original))
            for kind,pick in [("gold",truth),("wrong",indices("foil")),("pred",pred)]:
                changed = patch(pick)
                data[f"{kind}{end}"] = run(changed)
                data[f"{kind}_loop{end}"] = run(repeat(changed))
        arrays = {k:v.cpu().numpy() for k,v in data.items()}
        assert all(np.isfinite(a).all() for a in arrays.values())
        with file.with_suffix(".tmp").open("wb") as handle:
            np.savez(handle, **arrays)
        file.with_suffix(".tmp").replace(file)
        if first%128==0 or first+BATCH==len(rows):
            print(f"{first+BATCH}/{len(rows)} elapsed={time.monotonic()-start:.1f}s",
                  {k:round((arrays[k].argmax(1)==arrays['bridge' if k=='hop1' else 'y']).mean(),3)
                   for k in ['hop1','hop2','base','gold11','loop11','gold_loop11']})
    save("gpu_done.json",dict(seconds=time.monotonic()-start, peak_GiB=torch.cuda.max_memory_allocated()/2**30))
    print("GPU stage complete")


if __name__ == "__main__":
    main()
