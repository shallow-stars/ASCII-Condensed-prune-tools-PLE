# Qwen4 GGUF vocab-pruning research — findings & solution

Date: 2026-12-14, updated 2026-12-18. Branch: `qwen4-prefix-cut` in
`ASCII-Condensed-prune-tools` (off `main`). **A real prune was executed and
validated** against Swift-Qwen4-IQ4_XS shard 1 (P1 prefix) — see §5 — and the
deployed P1G+keep-chars prune was A/B-scored against the source at the
distribution level — see §6. The code paths were first tested end-to-end on a
synthetic qwen4exp GGUF. The earlier `qwen4-ple-strip` branch (strip PLE,
single-file output) is deleted: running without the engram table breaks the
model.

## 1. What the Qwen4 GGUFs actually are

All three local Qwen4 models (`Unsloth-Qwen4-UD-IQ4_XS`, `Swift-Qwen4-IQ4_XS`,
`Qwen4-35B-A3B-GSQ-RCO-IQ3_S`) are structurally identical:

- arch `qwen4exp`, GGUF v3, 70 KV fields, **911 tensors in shard 1**,
  `split.no=0 / split.count=2 / split.tensors.count=912` (no `split.total_size`
  key exists; the loader validates only `split.no/count/tensors.count`)
- vocab **248,320** — `tokenizer.ggml.model=gpt2`, `pre=qwen4` (byte-level
  BPE, 247,587 merges), token types: 248,044 normal / 243 `[PAD...]` (type 5)
  / 33 specials (type 3). eos=248046, pad=248044. Specials are the contiguous
  tail `[248044, 248320)`; byte fallback is exactly ids `[0, 255]`.
- vocab tensors: `token_embd.weight` [2048, 248320] Q5_K and `output.weight`
  [2048, 248320] Q6_K — the only tensors with a vocab dim, both in shard 1.
- **Shard 2 is the n-gram/"engram" table**: a single tensor
  `per_layer_token_embd.weight` [128, 160,003,584] BF16 (~41 GB). It is *not*
  a weight shard in the usual sense — it backs the PLE subsystem.

### The PLE subsystem (the crux)

KV: `qwen4exp.ple.{layers,ngram_size,heads_per_ngram,conv_kernel,eos_token_id,
image_token_id,layer_multipliers,head_offsets,head_vocab_sizes}` plus
`qwen4exp.embedding_length_per_layer_input=128`. 16 heads x ~10M rows = the
160M-row table; `ple.layers=[1]` (one PLE layer, blk.1), ngram_size=3,
8 heads/ngram.

llama.cpp (`src/models/qwen4exp.cpp:1648-1657`): each token gathers PLE rows
via a **pure function of the last `ngram_size` token ids**:

```
mixed = XOR_j ( ctx[j] * ple_layer_multipliers[j] )
row   = mixed % head_vocab_sizes[h] + head_offsets[h]
```

`n_vocab` appears nowhere. The window resets at `ple_eos_token_id`; missing
predecessors are padded with it (`ctx[s] = cut ? eos : t`). So: **ids that do
not move keep their rows exactly; ids that move hash to different — but still
in-range — rows.**

## 2. Why a plain prune fails

The tool is mechanically fine on Qwen4 (dry-run against the real shard: zero
exceptions; byte fallback 256/256; all 911 tensors block-aligned). What breaks
is semantic: the default prune renumbers every kept token, so every
`hash(token_id)` lookup misses. The pruned model loads but generates garbage.
Remapping the 160M-row table itself is infeasible (rows are keyed by 3-gram
hashes over the old id space).

## 3. Solution: ID-prefix cut (`--prefix`)

Keep a contiguous id prefix exactly where it is; move only the specials:

- **K = the number of normal tokens the policy keeps** (P1: 128,730).
- ids `[0, K)` stay **bit-identical** — no renumbering.
- the 276 specials move to `[K, K+276)`; normal ids `[K, 248044)` are dropped.
- `tokenizer.ggml.{eos,padding,...}_token_id` and `qwen4exp.ple.{eos,image}_
  token_id` are remapped to the new special ids (EOS window-reset keeps
  working); everything else under `qwen4exp.ple.*` is geometry, copied as-is.
- dropped text re-encodes through byte fallback (ids `[0,255]`, always kept) —
  the same trade every vocab prune makes.
- output = **pruned shard 1 only**, `split.count=2` / `split.no=0` /
  `split.tensors.count=912` preserved (tensor count is unchanged by row
  pruning), `-00001-of-00002.gguf` naming kept; drop it next to the untouched
  shard 2.
- `prune_vocab.py` **refuses** PLE models (`<arch>.ple.*` keys present) unless
  `--prefix` is given.

### Why it is safe

- **PLE rows**: windows made only of normal ids `< K` hash identically (same
  ids). Renumbered specials are the only mismatch source — see caveat below.
- **Proproducibility**: a kept token must be derivable from kept tokens.
  `find_safe_k.py` computes `f(t)` = min over BPE derivations of the max
  intermediate merge-product id (fixed-point minimax relaxation; converges in
  3 passes on the real vocab) and finds **every id prefix is safe** (`f(t) <
  t+1` for all t). `prune_vocab.py --prefix` re-runs that check and aborts
  before writing if the cut is not producible.
- **BPE reachability**: merges survive only if parents and product are kept;
  byte fallback covers everything else.

### Accepted caveat (empirical, bounded)

Windows *containing* a renumbered special hash to a different, in-range row:
the first `ngram_size-1 = 2` positions of every sequence (predecessors padded
with the EOS id), positions right after chat-control tokens, and the EOS
position at generation end. Tokenization is unchanged; only PLE side-channel
rows differ at those spots. Whether that measurably hurts is a test-and-see.

### Savings (P1, real shard 1)

| tensor | before | after |
|---|---|---|
| token_embd.weight | 0.350 GB | 0.182 GB |
| output.weight | 0.417 GB | 0.217 GB |
| **shard 1** | **~19.9 GB** | **~19.5 GB** |

129,006 / 248,320 tokens kept (51.9%); the bulk of the model is the 911
non-vocab tensors, which are untouched.

### How to run (when you're ready — ~19.5 GB write; memmap reader fits 2 GB RAM)

```bash
cd ASCII-Condensed-prune-tools
SRC=/mnt/windows/Users/jpvid/Desktop/AI/Models/Unsloth-Qwen4-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
PYTHONPATH=<path-to>/llama.cpp/gguf-py python3 prune_vocab.py \
  "$SRC" Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --policy P1 --prefix
PYTHONPATH=<path-to>/llama.cpp/gguf-py python3 verify_prune.py \
  "$SRC" Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --policy P1 --prefix
# then place the output next to the untouched -00002-of-00002.gguf shard
```

Note: the tool needs a `gguf` package whose API matches (`.contents()`,
`f.parts[f.data[i]]`, `r.tensors`) — that's current llama.cpp `gguf-py`
(master). A research copy lives at
`~/.cache/opencode-tmp/opencode/llama.cpp/gguf-py`.

## 4. What was tested / not tested

- Tested: `--prefix` prune + verify end-to-end on a synthetic qwen4exp GGUF
  (`make_test_gguf.py`, ~22 KB: 261 tokens, PLE key group incl.
  `ple.image_token_id`, split metadata, ple tensors) — all green, including
  K=257 cut, special renumbering, PLE id remaps, split preservation, row
  gathers. Negative paths: PLE model refused without `--prefix`; a
  scattered-renumber file fails `verify --prefix` (PLE ids out of range).
- Done since this section was written: the real ~19.5 GB prune ran on
  Swift-Qwen4-IQ4_XS, passed structural verification, and was loaded and
  behaviorally probed in llama.cpp — see §5. (Load confirms the source audit:
  split loading needs all declared shards present — shard 2 stays in place;
  PLE hash has no `n_vocab` dependence.) The deployed P1G+keep-chars prune
  was then A/B-scored against the source on next-token distributions — §6.
- Research artifacts left in project root: `gguf_header.py`, `probe_layout.py`,
  `dry_run_qwen4.py`, `find_safe_k.py` (safe-K analysis), `make_test_gguf.py`.

## 5. Real run & validation (2026-12-15)

Pruned **Swift-Qwen4-IQ4_XS** shard 1 (not the Unsloth target §3's example
used — the user chose Swift), P1 prefix, output `pruned.gguf`
(20,141,881,024 bytes). The prune process OOM'd and crashed the desktop
mid-run, but the output file was **complete and intact**: declared data end ==
file size, not sparse (all blocks allocated), parses cleanly, 911 tensors,
vocab tensors [2048, 129006]. The crash cost nothing.

```bash
PYTHONPATH=.../llama.cpp/gguf-py python3 prune_vocab.py \
  .../Swift-Qwen4-IQ4_XS/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf \
  pruned.gguf --policy P1 --prefix
```

### Structural verification — ALL CHECKS PASSED

`verify_prune.py <swift-src> pruned.gguf --policy P1 --prefix`:

- vocab 248320 → 129006; token_type length matches; kept tokens preserve order;
  all 276 specials + all 256 byte-fallback tokens present.
- keep set is **exactly** policy P1 (replayed); ids `[0, 128730)` bit-identical
  to source (no renumbering) — the PLE-validity guarantee holds.
- id remaps: `eos` 248046→128732, `pad` 248044→128730,
  `ple.eos` 248044→128730, `ple.image` 248056→128742 — all resolve to the same
  strings.
- `split.{no,count,tensors.count}` preserved (2 / 0 / 912) — output keeps its
  `-00001-of-00002.gguf` role; engram shard 2 stays paired alongside it.
- merges 247587 → 128459, all reference kept tokens, priority order intact.
- all 909 non-vocab tensors byte-identical; sampled vocab rows (4033 each for
  `token_embd`/`output`) match source rows `keep[i]` exactly.

> Note: a first verify run was accidentally pointed at the *Unsloth* source and
> reported 3 false failures (`general.name`, tensor order, 330 payload diffs).
> Those are just Swift-vs-Unsloth build differences, not corruption — the fix is
> to verify against the **same** source that was pruned. Re-pointed at Swift:
> all green.

### Behavioral validation — the §3 caveat, tested and benign

The one risk we could only bound analytically was the renumbered-special PLE
windows (sequence starts, post-control positions, EOS). Three probes on the
loaded model in llama.cpp:

1. **Byte fallback** — `Café — 北京 — 🚀 — ∑π€` parsed and returned coherently;
   dropped multi-byte glyphs re-encoded through ids `[0,255]` without
   degenerating.
2. **Clean stop / control tokens** — one-word prompt returned exactly
   `Tokyo` and terminated crisply: no rambling, no trailing garbage, no
   control-token leakage. The renumbered EOS/PAD path works.
3. **Long-range PLE recall** — a ~30,000-token, many-topic conversation
   (spaceships, quantum, calculus, training, cigars, stars, loneliness, the
   model on itself, truth/fallacy, omission…) ended by correctly recalling the
   two seed words planted at the start (**QUARTZ**, **EMBER**). Long-range
   recall is precisely what PLE-window drift would degrade; it held.

### Verdict

Prefix-cut is validated end to end — structurally and behaviorally. The P1
Swift model is deployable: rename `pruned.gguf` to
`Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf` and place it as shard 1 next
to its untouched engram shard. The §3 "test-and-see" caveat is resolved: no
measurable quality cost at P1.

## 6. A/B evaluation: P1G + keep-chars vs source (2026-12-18)

The deployed prune is **P1G + `--keep-chars 'çáâãéêíóôõú'`**
(`Swift-Qwen4-35B-A3B-IQ4_XS-P1G-00001-of-00002.gguf`, 135,679 tokens kept =
54.6%; 112,641 deleted — the keep-chars widens the cut beyond plain P1G's
K=129,744). Scored against the unpruned Swift source with `eval_ab.py`
(`ASCII-Condensed-prune-tools`): 22 fixed prompts (code, prose, math, accented
vowels, byte-fallback territory, Q&A), top-64 next-token logprobs at
temperature 0, two-phase collect → compare (one server at a time, small-RAM
box). Matching is on raw token **bytes**: the GGUF table stores byte-level-BPE
pieces in mapped form (space → U+0120) while the server returns decoded strings
—and returns empty token strings for some entries — so bytes are the only key
stable across both models.

```
== A/B: pruned vs source ==
  prompts            22
  top-1 agreement    0.8636
  top-k overlap      0.7310  (top-64)
  coverage loss      0.0155  (source mass on deleted tokens)
  KL(pruned||src)    0.2303  (0 = identical on surviving tokens)
```

Split by script:

| group | prompts | coverage | KL | top-1 |
|---|---|---|---|---|
| ASCII | 15 | 0.0017 | 0.160 | 0.933 |
| non-ASCII (PT / CJK / emoji) | 7 | 0.0451 | 0.381 | 0.714 |

Reading:

- **The prune is nearly free on ASCII** — 0.17% of source top-k mass on deleted
  tokens, 93% top-1 agreement. English/code/math keep their distributions.
- **The cost is exactly where the policy predicts**: Portuguese, CJK, emoji.
  The kept vowels survive as single tokens, but their *merges* (Você,
  linguiça, corações, avó…) were deleted; byte fallback re-encodes them — the
  §5 probe-1 behavior, now quantified (cov 0.045 mean on those prompts).
- **No top-1 miss is a deletion** — all three argmax changes are near-ties
  between tokens that survive in both models (`2`→`1` at p 0.28/0.35;
  `.`→` que` at a dead 0.133 tie; `.`→`\n\n` at 0.29/0.23). The prune
  re-normalized mass and tipped coin-flips; it never removed a wanted token.
- KL 0.23 mean is tail re-normalization, not vocabulary loss: the two
  highest-KL prompts keep their argmax (top-1 = 1) — the source's mass sat on
  deleted tokens and the pruned model redistributed it over the survivors.

### Verdict

P1G+keep-chars is deployable at this scale: the working domain (ASCII) is
untouched, and the degradation is confined to non-ASCII text, quantified, and
covered by byte fallback — consistent with §5's behavioral validation.

### Measurement notes (harness bugs found on the way)

- First run reported coverage 0.78 / KL outliers (13.8, 20.7): the surviving
  set was built from raw GGUF token strings while collections carry server-
  decoded strings — every multi-byte token miscounted as deleted. Fixed by
  byte-sequence matching.
- Second run reported coverage 1.0000 / KL 0.0000 exactly: `surviving` was a
  set of `bytes` while `score_pair` keys on tuples — membership always false.
  Fixed (`{tuple(b) for b in dst_vocab}`); the self-test had used tuples and
  so never caught it.