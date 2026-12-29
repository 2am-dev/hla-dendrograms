#!/usr/bin/env python3
"""Empirical checks: (a) are partial IPD sequences position-1 prefixes of full-length alleles?
(b) per-locus length histograms -> define the common (exon-standardized) region per locus."""
import re
from collections import Counter, defaultdict

PATH = "/home/z/my-project/upload/hla_prot.fasta"
allele_re = re.compile(r"HLA:(HLA\d+)\s+(\S+)")

recs = defaultdict(list)   # gene -> list of (allele, seq)
header, chunks = None, []
def flush():
    m = allele_re.match(header)
    if m:
        gene = m.group(2).split("*")[0]
        recs[gene].append((m.group(2), "".join(chunks)))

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

# ---------------- (a) are fragments prefixes? ----------------
# For each classical locus, compare fragment sequences against the most common
# full-length consensus start. A fragment that is a true N-terminal prefix will
# match some full-length allele for its entire length with 0 mismatches.
for gene in ["A", "B", "C", "DRB1", "DQB1", "DPB1", "DQA1", "DPA1"]:
    fulls = [s for a, s in recs[gene] if len(s) > 200]
    frags = [(a, s) for a, s in recs[gene] if 60 < len(s) <= 200]
    if not fulls or not frags:
        print(f"{gene}: fulls={len(fulls)} frags={len(frags)}")
        continue
    # consensus first 60 aa of full-length seqs
    L = min(60, min(len(s) for s in fulls))
    cons = "".join(Counter(s[i] for s in fulls).most_common(1)[0][0] for i in range(L))
    exact_prefix_hits = 0
    sample = frags[:2000]
    for a, s in sample:
        # does fragment match the consensus start (allow few mismatches, no gaps)?
        mism = sum(1 for i in range(min(len(s), L)) if s[i] != cons[i])
        if mism <= 2:
            exact_prefix_hits += 1
    print(f"{gene}: fulls={len(fulls)}, frags(60-200aa)={len(frags)}, "
          f"frag-start matches full consensus (<=2 mismatches in first {L}aa): {exact_prefix_hits}/{len(sample)}")

# ---------------- (b) length histograms ----------------
print("\nPer-locus length histograms (length: count), classical loci:")
for gene in ["A", "B", "C", "DRB1", "DQB1", "DQA1", "DPA1", "DPB1", "DRB3", "DRB4", "DRB5"]:
    h = Counter(len(s) for a, s in recs[gene])
    top = sorted(h.items(), key=lambda x: -x[1])[:8]
    print(f"  {gene:5s} n={len(recs[gene]):5d} -> {top}")
