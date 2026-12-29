"""Answer multiple-choice questions with an open model and keep its activations.

For every question each option is scored by the log-probability of its tokens
after "Question: ... Answer:". The model's answer is the option with the highest
log-probability per character. Saved per question: the four scores, whether the
answer was right, and the residual stream at the answer's last token, at four depths.
"""
import argparse, time, numpy as np, torch
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from transformers import AutoModelForCausalLM, AutoTokenizer

def table(repo, match):
    fs = sorted(f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and all(m in f for m in match))
    return [r for f in fs for r in pq.read_table(hf_hub_download(repo, f, repo_type="dataset")).to_pylist()]

def load(name, n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    if name == "sciq":
        for r in table("allenai/sciq", ["train"]):
            o = [r["correct_answer"], r["distractor1"], r["distractor2"], r["distractor3"]]
            out.append((r["question"], o, 0))
    else:
        rows = table("allenai/ai2_arc", ["ARC-Easy"]) if name == "arc_easy" else table("allenai/openbookqa", ["main"])
        for r in rows:
            c = r["choices"]
            if len(c["text"]) == 4 and r["answerKey"] in c["label"]:
                out.append((r.get("question") or r["question_stem"], c["text"], c["label"].index(r["answerKey"])))
    seen, uniq = set(), []
    for q in out:                                   # one copy of each question
        if q[0] not in seen and all(o.strip() for o in q[1]):
            seen.add(q[0]); uniq.append(q)
    idx = rng.permutation(len(uniq))[:n]
    res = []
    for i in idx:                                   # shuffle options, so position says nothing
        q, o, a = uniq[i]; p = rng.permutation(4)
        res.append((q, [o[j] for j in p], int(np.where(p == a)[0][0])))
    return res

@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model"); ap.add_argument("--data"); ap.add_argument("--n", type=int); ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).eval()
    L = model.config.num_hidden_layers
    layers = [round(L * f) for f in (0.25, 0.5, 0.75, 1.0)]
    Q = load(a.data, a.n)
    seqs = []
    for qi, (q, opts, _) in enumerate(Q):
        pre = f"Question: {q.strip()}\nAnswer:"
        np_ = len(tok(pre).input_ids)
        for oi, o in enumerate(opts):
            ids = tok(pre + " " + o.strip()).input_ids
            seqs.append((len(ids), qi, oi, np_, ids))
    seqs.sort(key=lambda s: s[0])
    S = np.zeros((len(Q), 4), np.float32); NT = np.zeros((len(Q), 4), np.int16)
    H = np.zeros((len(Q), 4, len(layers), model.config.hidden_size), np.float16)
    t = time.time(); done = 0; i = 0
    while i < len(seqs):
        j = i
        while j < len(seqs) and (j - i + 1) * seqs[j][0] <= 2048: j += 1
        b = seqs[i:max(j, i + 1)]; i += len(b)
        m = max(s[0] for s in b)
        x = torch.zeros(len(b), m, dtype=torch.long); mask = torch.zeros(len(b), m, dtype=torch.long)
        for k, s in enumerate(b): x[k, :s[0]] = torch.tensor(s[4]); mask[k, :s[0]] = 1   # right padding
        o = model.model(input_ids=x, attention_mask=mask, output_hidden_states=True)
        for k, (n, qi, oi, p, ids) in enumerate(b):
            lp = torch.log_softmax(model.lm_head(o.last_hidden_state[k, p-1:n-1]).float(), -1)
            S[qi, oi] = lp.gather(1, torch.tensor(ids[p:n])[:, None]).sum().item(); NT[qi, oi] = n - p
            for li, l in enumerate(layers): H[qi, oi, li] = o.hidden_states[l][k, n-1].float().numpy()
            done += n
    chars = np.array([[len(o.strip()) for o in q[1]] for q in Q])
    ans = (S / chars).argmax(1); gold = np.array([q[2] for q in Q])
    np.savez(a.out, S=S, chars=chars, NT=NT, ans=ans, gold=gold, layers=layers, H=H[np.arange(len(Q)), ans],
             text=np.array([q[0] + " || " + q[1][k] for q, k in zip(Q, ans)]))
    print(a.model, a.data, "n", len(Q), "accuracy %.3f" % (ans == gold).mean(), "tokens/s %.0f" % (done / (time.time() - t)), "s %.0f" % (time.time() - t), flush=True)
main()
