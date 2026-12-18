#!/usr/bin/env python3
"""A/B-evaluate a pruned GGUF against its source by next-token distribution.

A vocab prune only removes tokens; the question an A/B test answers is whether
the *distribution* over what remains is preserved. This scores the pruned model
("fruit") against the unpruned source ("tree") on four metrics:

  top-1 agreement   argmax next token identical to the source
  top-k overlap     mean Jaccard of the two top-k token sets
  coverage loss     mean source mass on tokens the prune deleted (the cost a
                    prune actually pays: the source wanted a token that no
                    longer exists)
  KL(pruned||src)   source distribution renormalized over the surviving
                    support, vs the pruned one; 0 = identical on kept tokens

The pruned vocab is a subset of the source (ids [0,K) + remapped specials), so
no id remap is needed. Comparison is by the token's raw *byte sequence*, not its
string: the GGUF token table stores byte-level-BPE pieces in the byte-to-Unicode
mapped form (space -> U+0120) while the server returns decoded strings - and for
some entries it returns an empty `token` string with the bytes still populated.
Bytes are the only key stable across both models. The surviving set is read from
the pruned GGUF's own token array (converted to bytes); deleted = source-minus-
surviving.

Two phases, because a small-RAM box runs one llama-server at a time:

  collect   query ONE llama-server for top-k next-token logprobs at each fixed
            prompt, save to JSONL.
  compare   load two collections (source + pruned) and both GGUFs, compute the
            four metrics, print a report and write a JSON summary.

Run recipe (sequential, one server at a time):

  # source model (keep its engram/PLE shard 2 paired)
  llama-server -m SRC-00001-of-00002.gguf --port 8081 -ngl 99 ...
  python3 eval_ab.py collect --endpoint http://127.0.0.1:8081 --out src.jsonl
  # pruned model
  llama-server -m DST-00001-of-00002.gguf --port 8082 -ngl 99 ...
  python3 eval_ab.py collect --endpoint http://127.0.0.1:8082 --out dst.jsonl
  # score (header-only GGUF reads, no inference)
  python3 eval_ab.py compare --src SRC-00001-of-00002.gguf \\
      --dst DST-00001-of-00002.gguf --src-collect src.jsonl \\
      --dst-collect dst.jsonl --out eval_report.json

Logprobs are read from the OpenAI-compatible /v1/completions endpoint
(max_tokens=1, logprobs=k, temperature=0). top_logprobs[0] is the next-token
distribution after the prompt. KL and coverage are computed over the returned
top-k only, so they are lower bounds on the true tail mass - fine for a
relative fruit-vs-tree comparison, and top-k is exactly the "Top %" test.

--self-test validates the metric core on synthetic logprobs (no server, no
models): identical distributions must score agreement 1 / coverage 0 / KL 0,
and a pruned-away spike must show up as coverage loss.
"""
import argparse
import json
import math
import sys
import urllib.request
import urllib.error

from gguf import GGUFReader

# ---------------------------------------------------------------- prompt set
# Fixed, deterministic. Covers code, prose, math, the accented vowels kept via
# --keep-chars (çáâãéêíóôõú), and byte-fallback territory (emoji/CJK/symbols)
# so coverage loss is measured where the prune actually bites.
PROMPTS = [
    # code
    "def fib(n):\n    return n if n < 2 else fib(n-1) + fib(n-2)\n\nprint(fib(",
    "for i in range(10):\n    if i % 2 == 0:\n        print(",
    "SELECT name, count(*) FROM users GROUP BY name HAVING count(",
    "git rebase -i HEAD~3   # this command opens an editor to",
    # prose
    "The history of computing is a history of abstraction. First the relay,",
    "In the middle of the contrast, the library was completely dark, except",
    "She sold the house and moved to the coast, where the weather was",
    # math
    "The derivative of x^2 with respect to x is",
    "To integrate e^x dx we get",
    "By the chain rule, d/dx sin(x^2) =",
    # accented vowels kept via --keep-chars (Portuguese / Spanish / French)
    "O café e a linguiça da avó",
    "linguiça, corações e a avó faziam um guisado",
    "Você já foi a Paris?",
    "çáâãéêíóôõú",
    # byte-fallback territory (dropped glyphs re-encode through ids [0,255])
    "Café — 北京 — 🚀 — ∑π€",
    "The emoji 🚀 and the Greek ∑ both appear",
    "A quick brown fox 🦊 jumps over the lazy dog 🐕",
    # reasoning / Q&A
    "Q: What is the capital of Japan?\nA:",
    "Q: What is 17 * 23?\nA:",
    "Explain in one sentence why the sky is blue:",
    "List the first three prime numbers:",
    "Translate 'good morning' to French:",
]


# ---------------------------------------------------------------- GGUF vocab
def vocab_strings(path):
    """Token strings from a GGUF, in id order. Header/memmap read only."""
    r = GGUFReader(path)
    tf = r.fields["tokenizer.ggml.tokens"]
    return [str(bytes(tf.parts[tf.data[i]]), "utf-8", "replace")
            for i in range(len(tf.data))]


# Byte-level BPE stores each token in the GPT-2 byte-to-Unicode mapped form
# (space -> U+0120, etc.), while the server hands back decoded strings and can
# return an empty `token` string for some entries (bytes still populated). The
# raw byte sequence is the only key that is stable across both models, so all
# matching goes through it.
_U2B = {}


def _init_u2b():
    if _U2B:
        return
    bs = (list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD))
          + list(range(0xAE, 0x100)))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(0x100 + n)
            n += 1
    for b, c in zip(bs, cs):
        _U2B[chr(c)] = b


def gguf_token_bytes(mapped):
    """GGUF mapped-form token string -> raw byte sequence."""
    _init_u2b()
    try:
        return bytes(_U2B[ch] for ch in mapped)
    except KeyError:
        return mapped.encode("utf-8", "replace")


def vocab_bytes(path):
    """Raw byte sequence of each GGUF vocab token, in id order."""
    r = GGUFReader(path)
    tf = r.fields["tokenizer.ggml.tokens"]
    return [gguf_token_bytes(str(bytes(tf.parts[tf.data[i]]), "utf-8", "replace"))
            for i in range(len(tf.data))]


# ---------------------------------------------------------------- collect
def fetch_model(endpoint):
    """Model id the server is actually serving (OpenAI /v1/models)."""
    url = endpoint.rstrip("/") + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, urllib.error.HTTPError) as e:
        raise SystemExit(f"cannot list models at {url}: {e}")
    ids = [m.get("id") for m in data.get("data", []) if m.get("id")]
    if not ids:
        raise SystemExit(f"no models at {url}: {json.dumps(data)[:200]}")
    if len(ids) > 1:
        raise SystemExit("server serves multiple models; pass --model <id>. "
                         "Candidates: " + ", ".join(ids))
    return ids[0]


def _topk_from_response(data):
    """Next-token top-logprobs list from whatever shape the server uses.

    This build:  choices[0].logprobs.content[0].top_logprobs
                 (list of {id, token, bytes, logprob}, best-first)
    OpenAI:      choices[0].logprobs.top_logprobs[0]
                 (dict {token: logprob}, or a list of {token, logprob})
    Returns a list of {token, logprob}-shaped dicts, or None.
    """
    choices = data.get("choices") or []
    ch = choices[0] if choices and isinstance(choices[0], dict) else {}
    lp = ch.get("logprobs") or {}

    # This build: logprobs.content[0].top_logprobs
    content = lp.get("content")
    if isinstance(content, list) and content and isinstance(content[0], dict):
        tlp = content[0].get("top_logprobs")
        if isinstance(tlp, list) and tlp and isinstance(tlp[0], dict):
            return tlp

    # OpenAI: logprobs.top_logprobs[0]
    tlp = lp.get("top_logprobs")
    if isinstance(tlp, list) and tlp:
        pos = tlp[0]
        if isinstance(pos, list):
            return pos
        if isinstance(pos, dict):
            return [{"token": t, "logprob": l} for t, l in pos.items()]
    return None


def collect(endpoint, model, prompts, topk, timeout=120):
    """Query one llama-server for top-k next-token logprobs per prompt."""
    out = []
    if not model:
        model = fetch_model(endpoint)
        print(f"using model {model!r}", flush=True)
    url = endpoint.rstrip("/") + "/v1/completions"
    for i, p in enumerate(prompts):
        body = json.dumps({
            "model": model, "prompt": p, "max_tokens": 1,
            "logprobs": topk, "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            raise SystemExit(f"prompt {i}: server returned {e.code}: "
                             f"{e.read()[:200]!r}")
        tlp = _topk_from_response(data)
        if not tlp:
            raise SystemExit(f"prompt {i}: no top_logprobs in response: "
                             f"{json.dumps(data)[:200]}")
        # bytes is the stable cross-model key; the token string can be empty.
        items = [(tuple(d["bytes"]) if "bytes" in d
                  else tuple(d["token"].encode()), d["logprob"]) for d in tlp]
        out.append({"prompt": p,
                    "bytes": [list(b) for b, _ in items],
                    "logprobs": [l for _, l in items]})
        print(f"  [{i+1}/{len(prompts)}] {len(items)} logprobs", flush=True)
    return out


# ---------------------------------------------------------------- metrics
def _probs(logprobs):
    xs = [math.exp(l) for l in logprobs]
    s = sum(xs)
    return [x / s for x in xs] if s > 0 else xs


def score_pair(src, dst, surviving, topk):
    """Metrics for one prompt. src/dst = {bytes, logprobs} (top-k, best first).

    surviving: set of byte sequences (tuples of ints) the pruned model can
               still emit.
    Returns (top1, jaccard, coverage, kl).
    """
    sb = [tuple(b) for b in src["bytes"]]
    db = [tuple(b) for b in dst["bytes"]]
    sp = _probs(src["logprobs"])
    dp = _probs(dst["logprobs"])

    top1 = 1.0 if sb and db and sb[0] == db[0] else 0.0

    ks = set(sb[:topk]); kd = set(db[:topk])
    union = ks | kd
    jac = len(ks & kd) / len(union) if union else 0.0

    # coverage: source mass on tokens the prune deleted (within its top-k)
    cov = sum(p for b, p in zip(sb, sp) if b not in surviving)

    # KL(pruned || src) over surviving support, renormalized, eps-smoothed.
    # Map both distributions onto the surviving tokens present in either top-k.
    srcd = dict(zip(sb, sp)); dstd = dict(zip(db, dp))
    sup = sorted((b for b in (set(srcd) | set(dstd)) if b in surviving),
                 key=lambda b: -(dstd.get(b, 0.0)))
    if sup:
        pd = {b: dstd.get(b, 0.0) for b in sup}
        ps = {b: srcd.get(b, 0.0) for b in sup}
        zd = sum(pd.values()) or 1.0; zs = sum(ps.values()) or 1.0
        eps = 1e-9
        kl = 0.0
        for b in sup:
            q = pd[b] / zd
            if q <= 0:
                continue
            p = (ps[b] / zs) * (1 - 2 * eps) + eps   # smooth src zeros
            kl += q * math.log(q / p)
    else:
        kl = 0.0
    return top1, jac, cov, kl


def evaluate(src_col, dst_col, surviving, topk):
    """Aggregate over prompts (matched by prompt text)."""
    dst_by = {d["prompt"]: d for d in dst_col}
    rows = []
    for s in src_col:
        d = dst_by.get(s["prompt"])
        if d is None:
            continue
        rows.append(score_pair(s, d, surviving, topk))
    if not rows:
        raise SystemExit("no prompts matched between the two collections")
    n = len(rows)
    mean = lambda j: sum(r[j] for r in rows) / n
    return {
        "prompts": n,
        "top1_agreement": mean(0),
        "topk_overlap_jaccard": mean(1),
        "coverage_loss": mean(2),
        "kl_pruned_vs_src": mean(3),
        "per_prompt": [
            {"prompt": s["prompt"][:60], "top1": r[0], "jaccard": r[1],
             "coverage": r[2], "kl": r[3]}
            for s, r in zip([x for x in src_col if x["prompt"] in dst_by], rows)
        ],
    }


# ---------------------------------------------------------------- self-test
def self_test():
    """Validate the metric core on synthetic logprobs. No server, no models."""
    lp = lambda ps: [math.log(p) for p in ps]
    B = lambda *ss: [list(s.encode()) for s in ss]
    surviving = {tuple(s.encode()) for s in ["a", "b", "c", "d"]}
    # identical -> agreement 1, coverage 0, KL 0
    src = {"bytes": B("a", "b", "c"), "logprobs": lp([0.5, 0.3, 0.2])}
    dst = {"bytes": B("a", "b", "c"), "logprobs": lp([0.5, 0.3, 0.2])}
    t, j, c, k = score_pair(src, dst, surviving, 3)
    assert t == 1.0 and abs(j - 1.0) < 1e-9 and c == 0.0 and k < 1e-6, (t, j, c, k)
    # pruned-away spike in src -> coverage loss; dst shifted to a kept token
    src2 = {"bytes": B("z", "a", "b"), "logprobs": lp([0.6, 0.25, 0.15])}
    dst2 = {"bytes": B("a", "b", "c"), "logprobs": lp([0.5, 0.3, 0.2])}
    t2, j2, c2, k2 = score_pair(src2, dst2, surviving, 3)
    assert c2 > 0.5, c2                 # 'z' is not surviving -> most mass lost
    assert t2 == 0.0, t2               # argmax z vs a
    assert k2 > 0.0, k2
    # a kept-token distribution shift -> KL > 0, coverage still 0
    src3 = {"bytes": B("a", "b", "c"), "logprobs": lp([0.34, 0.33, 0.33])}
    dst3 = {"bytes": B("a", "b", "c"), "logprobs": lp([0.8, 0.1, 0.1])}
    t3, j3, c3, k3 = score_pair(src3, dst3, surviving, 3)
    assert c3 == 0.0 and k3 > 0.05, (c3, k3)
    print("self-test: OK (identical=0/0/1, deleted-spike=coverage, shift=KL)")
    return 0


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("collect", help="query one llama-server, save JSONL")
    c.add_argument("--endpoint", required=True, help="llama-server base URL")
    c.add_argument("--model", default=None,
                   help="model id; default: first from GET /v1/models")
    c.add_argument("--out", required=True)
    c.add_argument("--topk", type=int, default=64)
    c.add_argument("--prompts", help="JSONL file of {prompt} (default: built-in set)")

    m = sub.add_parser("compare", help="score src vs dst collections")
    m.add_argument("--src", required=True, help="source GGUF (for vocab)")
    m.add_argument("--dst", required=True, help="pruned GGUF (surviving vocab)")
    m.add_argument("--src-collect", required=True)
    m.add_argument("--dst-collect", required=True)
    m.add_argument("--topk", type=int, default=64)
    m.add_argument("--out", help="write JSON summary here")

    sub.add_parser("self-test", help="validate metric core on synthetic data")

    a = ap.parse_args()

    if a.cmd == "self-test":
        sys.exit(self_test())

    if a.cmd == "collect":
        prompts = PROMPTS
        if a.prompts:
            prompts = [json.loads(l)["prompt"] for l in open(a.prompts) if l.strip()]
        print(f"collecting {len(prompts)} prompts x top-{a.topk} "
              f"from {a.endpoint}")
        rows = collect(a.endpoint, a.model, prompts, a.topk)
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {a.out} ({len(rows)} prompts)")
        return

    # compare
    src_col = [json.loads(l) for l in open(a.src_collect) if l.strip()]
    dst_col = [json.loads(l) for l in open(a.dst_collect) if l.strip()]
    for name, col in (("src", src_col), ("dst", dst_col)):
        if any("bytes" not in r for r in col):
            raise SystemExit(f"{name} collection lacks 'bytes'; re-run collect "
                             f"with the updated eval_ab.py")
    src_vocab = vocab_bytes(a.src)
    dst_vocab = vocab_bytes(a.dst)
    # score_pair keys on tuples of ints, so the surviving set must be tuples too
    surviving = {tuple(b) for b in dst_vocab}
    print(f"source vocab {len(src_vocab)}, pruned vocab {len(dst_vocab)}, "
          f"deleted {len(set(map(tuple, src_vocab)) - surviving)}")
    rep = evaluate(src_col, dst_col, surviving, a.topk)
    print("\n== A/B: pruned vs source ==")
    print(f"  prompts            {rep['prompts']}")
    print(f"  top-1 agreement    {rep['top1_agreement']:.4f}")
    print(f"  top-k overlap      {rep['topk_overlap_jaccard']:.4f}  (top-{a.topk})")
    print(f"  coverage loss      {rep['coverage_loss']:.4f}  "
          f"(source mass on deleted tokens)")
    print(f"  KL(pruned||src)    {rep['kl_pruned_vs_src']:.4f}  "
          f"(0 = identical on surviving tokens)")
    worst = sorted(rep["per_prompt"], key=lambda r: -r["coverage"])[:5]
    print("  highest coverage-loss prompts:")
    for r in worst:
        print(f"    cov={r['coverage']:.3f} kl={r['kl']:.3f}  {r['prompt']!r}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rep, f, indent=2)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
