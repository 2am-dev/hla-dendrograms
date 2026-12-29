#!/usr/bin/env python3
"""Phase 1: parse the IPD-IMGT/HLA protein FASTA, map every sequence of the 8
classical loci onto a full-length locus reference (k-mer anchored, gap-free),
extract the standard region in reference coordinates, dedupe, and save a pickle
for tree building (phase 2).

Mapping rationale: IPD reports partial alleles from the mature-chain start
(empirically confirmed), NOT from position 1, so fragments cannot be compared
directly to full-length precursors. Anchoring on an exact shared k-mer gives the
offset of any sequence within the reference; we then require the whole mapped
span to be gap-free and <=30% divergent (verification only - the anchor is
effectively unique). Sequences that fail (internal indels vs the reference,
frameshifted nulls) are excluded and recorded.
"""
import re, pickle
from collections import Counter, defaultdict

PATH = "/home/z/my-project/upload/hla_prot.fasta"
OUT_PKL = "/home/z/my-project/data/hla_processed.pkl"

CLASSICAL = ["A", "B", "C", "DRB1", "DQB1", "DQA1", "DPA1", "DPB1"]
IS_CLASS1 = {"A": True, "B": True, "C": True,
             "DRB1": False, "DQB1": False, "DQA1": False, "DPA1": False, "DPB1": False}

allele_re = re.compile(r"HLA:(HLA\d+)\s+(\S+)")

# ------------------------------------------------------------------ parse
per_locus = defaultdict(list)          # gene -> [(allele, seq)]
header, chunks = None, []
def flush():
    m = allele_re.match(header)
    if m:
        gene = m.group(2).split("*")[0]
        if gene in IS_CLASS1:
            per_locus[gene].append((m.group(2), "".join(chunks)))

with open(PATH) as f:
    for line in f:
        if line.startswith(">"):
            if header is not None:
                flush()
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line.strip())
if header is not None:
    flush()
print("parsed:", {g: len(v) for g, v in per_locus.items()})

# ------------------------------------------------------------------ mapping
def map_to_ref(seq, ref):
    """Return start offset of seq in ref coords, or None. Anchor on exact
    shared k-mers (checked at every occurrence), then verify the whole overlap
    is <=45% divergent. DQA1 lineages differ by ~30-35%, so the check must be
    loose enough for deep lineages while still rejecting indel frameshifts
    (~50% positional mismatch) and random placements (~95%)."""
    L = len(seq)
    if L < 25:
        return None
    best = None
    for k in (12, 10, 8):
        for p in range(0, max(1, L - k), 10):
            km = seq[p:p + k]
            if "X" in km or len(km) < k:
                continue
            idx = ref.find(km)
            while idx >= 0:
                s = idx - p
                idx = ref.find(km, idx + 1)
                if s < 0 or s > len(ref):
                    continue
                ov = min(L, len(ref) - s)
                if ov < 0.6 * L:
                    continue
                mism = sum(1 for a, b in zip(seq[:ov], ref[s:s + ov]) if a != b)
                if mism / ov <= 0.45 and (best is None or mism / ov < best[1]):
                    best = (s, mism / ov)
        if best is not None:
            return best[0]
    return None

processed = {}
for gene in CLASSICAL:
    recs = per_locus[gene]
    # ---- reference = most common full-length sequence
    len_counts = Counter(len(s) for _, s in recs)
    full_len_mode = max((L for L, c in len_counts.items() if L >= (250 if not IS_CLASS1[gene] else 350)),
                        key=lambda L: len_counts[L], default=None)
    fulls = [(a, s) for a, s in recs if full_len_mode and abs(len(s) - full_len_mode) <= 5]
    ref = Counter(s for _, s in fulls).most_common(1)[0][0]
    ref_name = [a for a, s in fulls if s == ref][0]

    # ---- map everything (fast gap-free route, NW star-alignment fallback)
    from Bio import Align
    aligner = Align.PairwiseAligner(
        mode="global",
        substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
        open_gap_score=-11, extend_gap_score=-1)

    def nw_region_extract(seq, ref, rs, re_):
        """Align seq to ref (star alignment); return region substring if the
        region is covered with no gap in the sequence, else None."""
        aln = aligner.align(ref, seq)[0]
        colmap = {}
        for (r0, r1), (s0, s1) in zip(aln.aligned[0], aln.aligned[1]):
            for k in range(r1 - r0):
                colmap[r0 + k] = s0 + k
        if all(c in colmap for c in range(rs, re_)):
            cols = [colmap[c] for c in range(rs, re_)]
            if cols[-1] - cols[0] + 1 == re_ - rs and cols[-1] < len(seq):
                return seq[cols[0]:cols[-1] + 1]
        return None

    spans = []                            # (allele, seq, start)
    map_fail, nw_rescued, region_gapped = [], [], []
    for a, s in recs:
        st = map_to_ref(s, ref)
        if st is not None:
            spans.append((a, s, st))
            continue
        # NW fallback: place via alignment, extract region directly
        reg = nw_region_extract(s, ref, 0, len(ref))      # full-ref first (coverage test)
        if reg is not None:                                # fully spans reference
            spans.append((a, s, 0))
        else:
            map_fail.append((a, s))
    # NOTE: map_fail entries are retried after the region is chosen (below).

    # ---- choose the standard region from the modal fragment span
    if IS_CLASS1[gene]:
        frag_lens = range(170, 196)
    else:
        frag_lens = range(78, 101)
    frag_spans = Counter((st, st + len(s)) for a, s, st in spans
                         if len(s) in frag_lens)
    if frag_spans:
        (rs, re_) = frag_spans.most_common(1)[0][0]
    else:                                 # fallback: modal span of any fragment
        frag_spans = Counter((st, st + len(s)) for a, s, st in spans
                             if len(s) < full_len_mode - 30)
        rs, re_ = frag_spans.most_common(1)[0][0]

    # ---- retry fast-route failures with NW extraction over the chosen region
    kept = []                             # (allele, trimmed region sequence)
    still_failed = []
    for a, s in map_fail:
        reg = nw_region_extract(s, ref, rs, re_)
        if reg is not None:
            kept.append((a, reg))
            nw_rescued.append(a)
        else:
            still_failed.append(a)

    # ---- extract region for the fast-mapped sequences
    no_cover = []
    for a, s, st in spans:
        en = st + len(s)
        if st <= rs and en >= re_:
            kept.append((a, s[rs - st: re_ - st]))
        else:
            no_cover.append(a)
    nulls = [a for a, t in kept if t and a.endswith("N")]
    kept = [(a, t) for a, t in kept if not a.endswith("N")]

    # ---- dedupe trimmed sequences, record merges
    groups = defaultdict(list)
    for a, t in kept:
        groups[t].append(a)
    uniq = []                             # (representative, trimmed, merged_names)
    for t, names in groups.items():
        rep = sorted(names)[0]
        uniq.append((rep, t, names))
    uniq.sort(key=lambda x: x[0])

    # ---- full-length variant (class I only): sequences spanning the whole reference
    full_uniq = []
    if IS_CLASS1[gene]:
        fullrecs = [(a, s) for a, s, st in spans
                    if st == 0 and st + len(s) >= len(ref) - 3]
        full_groups = defaultdict(list)
        for a, s in fullrecs:
            if not a.endswith("N"):
                full_groups[s].append(a)
        full_uniq = [(sorted(names)[0], s, names) for s, names in full_groups.items()]
        full_uniq.sort(key=lambda x: x[0])

    processed[gene] = dict(
        ref_name=ref_name, ref=ref,
        region=(rs, re_), region_len=re_ - rs,
        uniq=uniq, nulls=nulls, map_fail=still_failed, no_cover=no_cover,
        n_raw=len(recs), n_mapped=len(spans) + len(nw_rescued),
        full_uniq=full_uniq, nw_rescued=nw_rescued,
    )
    print(f"{gene:5s} ref={ref_name:20s} region=ref[{rs}:{re_}] ({re_-rs} aa) | "
          f"raw={len(recs)} kept={len(kept)} nw_rescued={len(nw_rescued)} "
          f"map_fail={len(still_failed)} no_cover={len(no_cover)} nulls={len(nulls)} "
          f"unique_trimmed={len(uniq)}")

with open(OUT_PKL, "wb") as f:
    pickle.dump(processed, f)
print("saved", OUT_PKL)
