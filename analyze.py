"""CPU-only analysis. No test labels used to select layers or fit policies."""
import csv, json
from pathlib import Path
import numpy as np
from tasks import ROOT, SEED, SPLITS, LABELS, examples, validate

OUT = ROOT/"runs/pilot"


def read(name):
    return json.loads((OUT/name).read_text())


def load():
    meta = read("meta.json")
    rows = read("tasks.json")
    validate(rows)
    assert rows == list(examples())
    assert read("gpu_done.json") and read("controls_done.json")
    arrays = {}
    for i in range(0,len(rows),meta["batch"]):
        for prefix in ("batch", "ctrl", "internal"):
            with np.load(OUT/f"{prefix}_{i:04}.npz") as chunk:
                for key in chunk.files:
                    arrays.setdefault(key,[]).append(chunk[key])
    d = {k:np.concatenate(v) for k,v in arrays.items()}
    assert all(len(a)==len(rows) and np.isfinite(a).all() for a in d.values())
    assert [LABELS[i] for i in d['y']]==[r["answer"] for r in rows]
    assert np.array_equal(d["bridge"],[r["who"] for r in rows])
    return rows,meta,d


def auc(y,s):
    a,b = s[y],s[~y]
    if not len(a)*len(b):
        return None
    return round(float((a[:,None]>b).mean()+.5*(a[:,None]==b).mean()),4)


def dist(delta):
    # Each pair shares the query entities and a swapped label assignment.
    pairs = delta.reshape(-1,2).mean(1)
    rng = np.random.default_rng(SEED)
    sampled = rng.choice(pairs,(5000,len(pairs))).mean(1)
    return [round(float(x)*100,3) for x in (pairs.mean(),*np.quantile(sampled,[.025,.975]))]


def ridge(features, targets, train):
    x = features.astype(np.float64)
    x -= x[train].mean(0)
    x /= np.maximum(x[train].std(0),1e-6)
    z = x[train]
    k = z @ z.T / x.shape[1]
    y = targets[train].astype(float)
    return y.mean(0)+(x @ z.T / x.shape[1]) @ np.linalg.solve(k+np.eye(len(k)),y-y.mean(0))


def analyze():
    rows,meta,d = load()
    splits = {s:np.array([r["split"]==s for r in rows]) for s in SPLITS}
    train,dev = splits["train"], splits["dev"]
    scores = {k:a for k,a in d.items() if a.ndim==2 and a.shape[1]==4}
    pred = {k:a.argmax(1) for k,a in scores.items()}
    ok = {k:v==d["bridge" if k in ("hop1","readout") else "y"] for k,v in pred.items()}
    same = pred["readout"] == pred["hop1"]
    for suffix in ("7","_loop7"):
        assert np.allclose(scores["internal"+suffix][same],scores["pred"+suffix][same])
    both = ok["hop1"] & ok["hop2"]
    for end in meta["ends"]:
        for tag in ("","_loop"):
            for ref,mask in (("gold",ok["hop1"]),("wrong",pred["hop1"]==[r["foil"] for r in rows])):
                assert np.allclose(scores[f"pred{tag}{end}"][mask],scores[f"{ref}{tag}{end}"][mask])
    # Choose one common window on dev to avoid cherry-picking separate arms on test.
    end = max(meta["ends"],key=lambda e:ok[f"pred_loop{e}"][dev].mean())
    actions = ["base",f"pred{end}",f"loop{end}",f"pred_loop{end}"]
    best_fixed = max(["base"]+[f"{k}{e}" for e in meta["ends"] for k in ["pred","loop","pred_loop"]],
                     key=lambda k:ok[k][dev].mean())
    B,S,L,J = (ok[k] for k in actions)
    # Decision uses only the unmodified query state. Alternative baseline uses full base logits.
    delta = np.stack([ok[k].astype(int)-B for k in actions],axis=1)
    targets = np.column_stack((delta,~B,~B & J))
    logits = d["base"].astype(float)
    p = np.exp(logits-logits.max(1,keepdims=True))
    p /= p.sum(1,keepdims=True)
    margin = np.sort(logits,axis=1)[:,-1]-np.sort(logits,axis=1)[:,-2]
    feat = np.column_stack((margin,-(p*np.log(p)).sum(1),np.sort(p,axis=1)))
    estimates = {name:ridge(f,targets,train) for name,f in
                 [("hidden",d[f"h{end}"]),("confidence",feat)]}
    choices = {}
    for name,q in estimates.items():
        choices[name] = np.argmax(q[:,:4],axis=1)
        pred[name] = np.stack([pred[k] for k in actions],axis=1)[np.arange(len(rows)),choices[name]]
        ok[name] = pred[name]==d["y"]
    results = dict(selected_end=end,actions=actions,best_fixed=best_fixed,splits={})
    for s,mask in splits.items():
        b = B[mask]
        comp = both & ~B & mask
        stats = dict(n=int(mask.sum()), both=int(both[mask].sum()),composition_errors=int(comp.sum()),
                     gold_joint_only=int((comp & ~ok[f"gold{end}"] & ~L & ok[f"gold_loop{end}"]).sum()),
                     joint_only=int((~B & ~S & ~L & J & mask).sum()),
                     exclusive_damage=int((B & S & L & ~J & mask).sum()),
                     interaction_pp=dist((J.astype(int)-S-L+B)[mask]),
                     joint_minus_direct_pp=dist((J.astype(int)-S)[mask]),
                     joint_minus_loop_pp=dist((J.astype(int)-L)[mask]),
                     internal_minus_loop_pp=dist((ok["internal_loop7"].astype(int)-ok["loop7"])[mask]),
                     internal_joint_only=int((~B & ~ok["internal7"] & ~ok["loop7"] & ok["internal_loop7"] & mask).sum()),
                     joint_minus_noise_loop_pp=dist((J.astype(int)-ok[f"noise_loop{end}"])[mask]),
                     hidden_minus_fixed_pp=dist((ok["hidden"].astype(int)-ok[best_fixed])[mask]),
                     hidden_minus_confidence_pp=dist((ok["hidden"].astype(int)-ok["confidence"])[mask]),
                     probe={},methods={})
        for name,q in estimates.items():
            stats["probe"][name] = {
                "error_auc":auc(~b,q[mask,4]), "joint_repair_auc_given_error":auc(J[mask & ~B],q[mask & ~B,5]),
                "choices":np.bincount(choices[name][mask],minlength=4).tolist()}
        for k,a in ok.items():
            c=a[mask]
            m=dict(correct=int(c.sum()),acc=round(float(c.mean()*100),3))
            if k not in ("hop1","hop2","readout"):
                m.update(repair=int((~b & c).sum()),damage=int((b & ~c).sum()),
                         pair_both=int(c.reshape(-1,2).all(1).sum()),composition_repaired=int(a[comp].sum()),
                         vs_base_pp=dist(c.astype(int)-b))
            stats["methods"][k]=m
        results["splits"][s] = stats
        print(s,stats["composition_errors"],{k:stats['methods'][k]['acc'] for k in
              ["hop1","hop2",*actions,"explicit","hidden","confidence"]})
    (OUT/"summary.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
    with (OUT/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        out=csv.writer(f)
        out.writerow(["id","split","pair","variant","bridge","answer","composition_error","only_joint",
                      *pred,"hidden_choice","confidence_choice","query"])
        for i,r in enumerate(rows):
            out.writerow([i,r["split"],r["pair"],r["variant"],r["bridge"],r["answer"],
                          int(both[i] and not B[i]),int(not (B[i] or S[i] or L[i]) and J[i]),
                          *[r["cities"][v[i]] if k in ("hop1","readout") else LABELS[v[i]] for k,v in pred.items()],
                          *[actions[c[i]] for c in choices.values()],r["query"]])
    return results


if __name__=="__main__":
    analyze()
