#!/usr/bin/env python3
"""Fast streaming analysis of the big IPD-IMGT/HLA protein FASTA (fixed regex)."""
import re
import pickle
from collections import Counter, defaultdict

PATH = "/home/z/my-project/upload/hla_prot.fasta"

total = 0
per_gene = Counter()
groups2 = {}   # 2-field group (A*01:01) -> longest sequence (representative)
groups1 = {}   # 1-field group (A*01)    -> longest sequence (representative)
members2 = defaultdict(int)   # 2-field group -> number of alleles in it
uniq_seq_hashes = set()
lengths = Counter()
bad_headers = 0

allele_re = re.compile(r"HLA:(HLA\d+)\s+(\S+)")

def flush(header, chunks):
    global total, bad_headers
    m = allele_re.match(header)
    if not m:
        bad_headers += 1
        return
    allele = m.group(2)                     # e.g. A*01:01:01:01 or DRB1*01:08:02:01N
    seq = "".join(chunks)
    total += 1
    gene = allele.split("*")[0]
    per_gene[gene] += 1
    lengths[len(seq)] += 1
    f = allele.split(":")                   # [A*01, 01, 01, 01]
    if len(f) >= 2:                         # at least 2 fields (gene*F1:F2)
        g2 = f"{f[0]}:{f[1]}"               # A*01:01
        members2[g2] += 1
        if g2 not in groups2 or len(seq) > len(groups2[g2]):
            groups2[g2] = seq
    g1 = f[0]                               # A*01
    if g1 not in groups1 or len(seq) > len(groups1[g1]):
        groups1[g1] = seq
    uniq_seq_hashes.add(hash(seq))

header, chunks = None, []
with open(PATH) as f:
    for line in f:
        if line.startswith(">"):
            if header is not None:
                flush(header, chunks)
            header = line[1:].strip()
            chunks = []
        else:
            chunks.append(line.strip())
if header is not None:
    flush(header, chunks)

print(f"Total alleles: {total}   (unparsed headers: {bad_headers})")
print(f"Unique protein sequences: {len(uniq_seq_hashes)}")
print(f"Unique 2-field allele groups: {len(groups2)}")
print(f"Unique 1-field allele groups: {len(groups1)}")

genes = sorted(per_gene, key=lambda g: -per_gene[g])
print("\nPer-gene: alleles | 2-field groups | 1-field groups")
for g in genes:
    n2 = sum(1 for k in members2 if k.split("*")[0] == g)
    n1 = sum(1 for k in groups1 if k.split("*")[0] == g)
    print(f"  {g:6s} {per_gene[g]:6d} | {n2:5d} | {n1:4d}")

print("\nTop-10 sequence lengths:", lengths.most_common(10))

# length distribution of chosen representatives
rep2lens = Counter(len(s) for s in groups2.values())
print("Representative (longest) seq lengths, top 10:", rep2lens.most_common(10))

with open("/home/z/my-project/data/hla_groups.pkl", "wb") as f:
    pickle.dump({"groups2": groups2, "groups1": groups1, "members2": dict(members2),
                 "per_gene": dict(per_gene)}, f)
print("Saved groups pickle -> data/hla_groups.pkl")
