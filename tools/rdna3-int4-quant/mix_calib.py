"""Interleave plain-text files (one per language) into one GPTQ calibration file.

Optional: for English and general use, skip this and give gptq_layerwise.py wiki.train.raw directly.

Each file contributes the same amount of text (times its --weight), and paragraphs are interleaved in
proportion, so the calibration sequences that gptq_layerwise.py spreads over the file see every language
throughout. Text is normalized to Unicode NFC (precomposed accents, as in most web text), blank lines that
hold only spaces count as paragraph breaks (WikiText's format), and files without blank lines (one sentence
per line) are cut into paragraphs of a few lines.

Give --tokenizer, so that the amount is counted in the model's tokens: that is what calibration sees. Counted in
characters (--chars), a language that needs many tokens per character crowds out the others: accented Greek takes
several times as many as English.

Use --weight to give a file a bigger share, for example English when the model's job is translating into
English, and add translation pairs made with make_pairs.py:

    python mix_calib.py calib_mix.txt --tokenizer Qwen/Qwen3.8-27B --weight wiki.train.raw=4 \\
        wiki.train.raw pairs_grc_en.txt ar.txt he.txt tr.txt el.txt it.txt es.txt fr.txt
"""
import argparse, itertools, os, re, unicodedata
from dataclasses import dataclass

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("inputs", nargs="+", help="UTF-8 text files, one per language")
ap.add_argument("--tokenizer", metavar="MODEL", help="model folder or Hugging Face name: count in this model's tokens (recommended)")
ap.add_argument("--tokens", type=int, default=200_000, help="with --tokenizer: tokens taken from each file (before --weight)")
ap.add_argument("--chars", type=int, default=400_000, help="without --tokenizer: characters taken from each file (before --weight)")
ap.add_argument("--weight", action="append", default=[], metavar="FILE=N",
                help="take N times as much from FILE (by path or file name); repeatable, N may be fractional")
ap.add_argument("--para", type=int, default=2000, help="longest paragraph in characters; longer blocks are split at line ends")
a = ap.parse_args()

weights = {}
for w in a.weight:
    name, sep, val = w.rpartition("=")
    try:
        if not sep or not name or float(val) <= 0:
            raise ValueError
        weights[name] = float(val)
    except ValueError:
        ap.error(f"--weight {w}: expected FILE=N with N above 0")
unused = set(weights) - {p for p in a.inputs} - {os.path.basename(p) for p in a.inputs}
if unused:
    ap.error(f"--weight names a file that is not an input: {', '.join(sorted(unused))}")


def counter():
    """-> a function that gives the size of each paragraph in a list"""
    if not a.tokenizer:
        return lambda paras: [len(p) for p in paras]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    return lambda paras: [len(ids) for ids in tok(paras, add_special_tokens=False)["input_ids"]]


sizes = counter()
unit, amount = ("tokens", a.tokens) if a.tokenizer else ("characters", a.chars)


def paragraphs(text):
    for block in re.split(r"\n[ \t\r\f\v]*\n", text):
        block = block.strip()
        if len(block) <= a.para:
            if block: yield block
            continue
        cur = ""                                                     # one sentence per line, or a whole file without blank lines
        for line in block.splitlines():
            line = line.strip()
            if not line: continue
            if cur and len(cur) + 1 + len(line) > a.para:
                yield cur; cur = ""
            while len(line) > a.para:                                # a single huge line: cut at a space
                cut = line.rfind(" ", 0, a.para)
                cut = cut if cut > a.para // 2 else a.para
                yield line[:cut].strip(); line = line[cut:].strip()
            cur = cur + "\n" + line if cur else line
        if cur: yield cur


@dataclass
class Source:
    name: str
    paras: list        # (text, size) in the chosen unit
    size: int
    budget: int
    weight: float
    pos: int = 0
    done: int = 0


sources: list[Source] = []
for path in a.inputs:
    weight = weights.get(path, weights.get(os.path.basename(path), 1.0))
    budget = int(amount * weight)
    with open(path, encoding="utf-8", errors="replace") as f:
        text = unicodedata.normalize("NFC", f.read())
    taken, n, paras = [], 0, paragraphs(text)
    while n < budget and (batch := list(itertools.islice(paras, 64))):
        for p, size in zip(batch, sizes(batch)):
            if n >= budget:
                break
            taken.append((p, size))
            n += size
    sources.append(Source(os.path.basename(path), taken, n, budget, weight))

# interleave by share: always continue the file that is furthest behind its own total
total = sum(s.size for s in sources)
with open(a.out, "w", encoding="utf-8") as out:
    live = [s for s in sources if s.paras]
    while live:
        cur = min(live, key=lambda s: s.done / s.size)
        para, size = cur.paras[cur.pos]
        out.write(para + "\n\n")
        cur.pos += 1
        cur.done += size
        if cur.pos == len(cur.paras):
            live.remove(cur)

for s in sources:
    share = 100.0 * s.size / total if total else 0.0
    note = "  (short: add more text)" if s.size < s.budget // 2 else ""
    w = f", weight {s.weight:g}" if s.weight != 1.0 else ""
    print(f"{s.name}: {len(s.paras)} paragraphs, {s.size} {unit}, {share:.1f}% of the mix{w}{note}")
print(f"wrote {a.out}: {total} {unit}")
