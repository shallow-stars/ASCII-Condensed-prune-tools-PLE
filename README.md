# ASCII-Condensed Prune Tools

Vocabulary pruning for byte-level BPE GGUF models.

A multilingual vocab is mostly dead weight for English and code work. Dropping
the unused tokens shrinks `token_embd.weight` and `output.weight`, which is
where a large fraction of a small quant's file size lives. Rows are gathered in
quantized space — no dequant/requant — so every surviving row is bit-identical
to the source.

## Tools

| | |
|---|---|
| `vocab_audit.py SRC.gguf OUT.json` | Bucket the vocab by Unicode script. Run first to see what is actually in there. |
| `scan_nonascii.py SRC.gguf` | List non-ASCII characters the vocab holds as single tokens, by category. Use it to decide a keep-set against the real vocab instead of from memory. |
| `prune_vocab.py SRC.gguf DST.gguf --policy P1M` | Do the prune. |
| `verify_prune.py SRC.gguf DST.gguf --policy P1M` | Check the result. Non-zero exit on any failure. |
| `eval_ab.py` | A/B-score a pruned model against its source on next-token distributions (KL, top-k overlap, coverage loss). `self-test` / `collect` / `compare` subcommands. |

PLE models (Qwen4 / `qwen4exp`) additionally require `--prefix` on both commands
— without it the prune refuses. See [PLE models](#ple-models---prefix).

## Policies

Each is defined per-character, which keeps the set closed under substring: every
merge producing a kept token has kept parents, so BPE reachability survives.

| | |
|---|---|
| `P1` | ASCII |
| `P2` | ASCII + Latin-1 / Latin-Extended-A |
| `P1M` | ASCII + math and typography symbols |
| `P1G` | P1M + Greek, box-drawing, status glyphs, units, currency |

`--keep-chars 'πλΩ'` adds characters; `--drop-chars` removes them from the
policy set. ASCII cannot be dropped — that would break substring closure and
byte fallback.

Byte-fallback tokens, specials, and partial-UTF-8 fragments are always kept, so
a pruned model can still represent any text; dropped characters just cost one
token per UTF-8 byte instead of one per character.

## PLE models (`--prefix`)

Models with a PLE n-gram hash-embedding subsystem (`<arch>.ple.*` KV keys —
Qwen4 / `qwen4exp` and friends) address a hash-embedded table by
`hash(window of token ids)`. The default prune renumbers every kept token, so
every lookup misses and the model generates garbage; such models are refused
unless `--prefix` is given.

`--prefix` does an ID-prefix cut instead: K = the number of normal tokens the
policy keeps; ids `[0, K)` stay exactly where they are, the specials (all at
the tail) move to `[K, K + n_specials)`, and the `ple.eos/image_token_id` keys
follow. Windows made only of kept normal ids hash identically, so the table
(stored in a sibling shard, left untouched) stays valid. The cut is checked for
derivability — every kept token must be derivable from ids below it — and the
run aborts before writing if not. Dropped text re-encodes through byte fallback
as usual.

Caveat: windows containing a renumbered special (sequence starts, positions
after chat-control tokens, EOS) hash to a different, in-range row. Tokenization
itself is unchanged. This was tested on a real run (Swift-Qwen4-IQ4_XS, P1):
byte fallback, a clean EOS/control-token stop, and ~30k-token long-range recall
all held — no measurable quality cost. See `PLE_REPORT.md` §5.

For split models, prune shard 1 only: `split.count`/`split.no` are preserved,
so the output keeps its `-0000N-of-0000M.gguf` name and goes next to the
untouched sibling shards.

The prefix cut is shard-agnostic by construction — it gathers only the two vocab
tensors and keeps ids `[0, K)` stable, and the PLE table is a non-vocab tensor
copied verbatim — so it should work on a single-shard release too. Everything
validated here was the 2-shard Unsloth/Swift split (shard 1 pruned, shard 2
engram left paired); a single-shard run is untested, not known-bad.

## Verifying

`verify_prune.py` always runs the structural checks — kept tokens exist in the
source and keep their order, specials and all 256 byte-fallback tokens survive,
merges reference only kept tokens and keep their priority, non-vocab tensors are
byte-identical, sampled vocab rows match their source rows.

Passing `--policy` adds the check the structural ones cannot make: that the
gather implemented the policy you asked for. A prune run with the wrong
`--policy` produces a perfectly consistent file containing the wrong tokens and
passes everything else, so this replays the keep-set construction against the
source and demands an exact match. Pass the same flags you pruned with —
including `--prefix`, which additionally checks that ids below the cut are
bit-identical and that the PLE eos/image ids followed the specials.

## A/B evaluation

`eval_ab.py` measures what a prune actually costs, beyond "the file parses."
It scores the pruned model ("fruit") against the unpruned source ("tree") on
four next-token metrics over a fixed prompt set: **top-1 agreement**, **top-k
overlap** (Jaccard), **coverage loss** (source probability mass on tokens the
prune deleted — the cost a prune really pays), and **KL(pruned‖source)** over
the surviving support. Comparison is by token *string*, so it is robust to any
`--policy` / `--keep-chars` combination; the surviving set is read from the
pruned GGUF's own token array.

Two phases, because a small-RAM box runs one server at a time:

```bash
mkdir -p AB_Eval_Files
# 1. serve the SOURCE, collect its logprobs
python3 eval_ab.py collect --endpoint http://127.0.0.1:8080 --out AB_Eval_Files/src.jsonl
# 2. serve the PRUNED model, collect the same prompts
python3 eval_ab.py collect --endpoint http://127.0.0.1:8080 --out AB_Eval_Files/dst.jsonl
# 3. score (header-only GGUF reads, no inference)
python3 eval_ab.py compare --src SRC.gguf --dst DST.gguf \
    --src-collect AB_Eval_Files/src.jsonl --dst-collect AB_Eval_Files/dst.jsonl --out AB_Eval_Files/report.json
```

`self-test` validates the metric core on synthetic logprobs (identical
distributions → agreement 1 / coverage 0 / KL 0; a pruned-away spike →
coverage loss; a kept-token shift → KL > 0). Logprobs come from
`/v1/completions` with `max_tokens=1`, `temperature=0`, `logprobs=k`; KL and
coverage are computed over the returned top-k, so they are lower bounds on the
true tail — fine for relative fruit-vs-tree comparison.

## Requirements

Python 3, `numpy`, `gguf`. `regex` is optional and improves script detection in
`vocab_audit.py`.

The vocab must be byte-level BPE (`tokenizer.ggml.model` = `gpt2` or `bpe`) —
checked, and refused otherwise. An SPM vocab stores pieces as raw UTF-8 with a
U+2581 marker, so the GPT-2 byte reversal would silently produce wrong bytes
rather than fail. Nothing else is architecture-specific; metadata is copied key
by key.

## Notes

`P1M_EXTRA` is frozen: a model was built with it, and `verify_prune --policy
P1M` still has to reproduce that set exactly. New characters go in `P1G`.

Some kept characters are inert on any given model — nothing in the Qwen3.5
vocab contains U+221E or U+2211, for instance. Harmless, and they still apply to
vocabs that do carry them.
