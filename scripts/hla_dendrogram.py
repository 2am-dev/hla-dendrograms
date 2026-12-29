#!/usr/bin/env python3
"""
Build a dendrogram from a FASTA file of (protein) sequences.

Workflow
--------
1. Parse FASTA (clean labels -> allele names).
2. Pairwise global alignment (Needleman-Wunsch, BLOSUM62, BLAST-like gap penalties)
   -> pairwise percent-identity p-distance matrix.
   (If MUSCLE/MAFFT were installed, one would instead build one multiple
   sequence alignment first; for distance-based trees the result is
   equivalent for short, closely related proteins.)
3. Build trees from the distance matrix:
   - Neighbor-Joining (NJ)
   - UPGMA
4. Draw the dendrogram (PNG/PDF) and export Newick + distance matrix CSV.

Usage: python hla_dendrogram.py <input.fasta>
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Bio import Align, SeqIO, Phylo
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
from Bio.Phylo.Consensus import get_support

INPUT = sys.argv[1] if len(sys.argv) > 1 else "/home/z/my-project/data/hla_sequences.fasta"
OUTDIR = "/home/z/my-project/download"
os.makedirs(OUTDIR, exist_ok=True)

# ---------------------------------------------------------------- 1. parse
records = list(SeqIO.parse(INPUT, "fasta"))
labels = []
for r in records:
    # ">HLA:HLA00001 A*01:01:01:01 365 bp"  ->  "A*01:01:01:01"
    name = r.description.split()[1] if len(r.description.split()) > 1 else r.id
    labels.append(name)

seqs = [str(r.seq).upper() for r in records]
n = len(seqs)
print(f"Parsed {n} sequences: {', '.join(labels)}")

# ------------------------------------------------- 2. pairwise alignment
aligner = Align.PairwiseAligner(
    mode="global",
    substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
    open_gap_score=-11,
    extend_gap_score=-1,
)

def pairwise_identity(s1, s2):
    """Percent identity between two sequences from their optimal global alignment."""
    aln = aligner.align(s1, s2)[0]  # best scoring alignment
    a, b = aln[0], aln[1]
    m = sum(1 for x, y in zip(a, b) if x == y and x != "-")
    cols = sum(1 for x, y in zip(a, b) if not (x == "-" and y == "-"))
    return m / cols if cols else 0.0

dist = np.zeros((n, n))
ident = np.zeros((n, n))
for i in range(n):
    for j in range(i + 1, n):
        p = pairwise_identity(seqs[i], seqs[j])
        ident[i, j] = ident[j, i] = p
        dist[i, j] = dist[j, i] = 1.0 - p

print("\nPairwise percent identity:")
hdr = " " * 16 + "".join(f"{l[-8:]:>10}" for l in labels)
print(hdr)
for i, l in enumerate(labels):
    row = "".join(f"{ident[i,j]*100:10.1f}" for j in range(n))
    print(f"{l[-16:]:>16}{row}")

# distance matrix CSV
csv_path = os.path.join(OUTDIR, "hla_distance_matrix.csv")
with open(csv_path, "w") as f:
    f.write("," + ",".join(labels) + "\n")
    for i, l in enumerate(labels):
        f.write(l + "," + ",".join(f"{dist[i,j]:.6f}" for j in range(n)) + "\n")
print(f"\nSaved distance matrix -> {csv_path}")

# ------------------------------------------------------- 3. build trees
lower = [dist[i, j] for i in range(n) for j in range(i)]  # condensed lower triangle
dm = DistanceMatrix(names=labels, matrix=[[dist[i, j] for j in range(i + 1)] for i in range(n)])
constructor = DistanceTreeConstructor()

nj_tree = constructor.nj(dm)
upgma_tree = constructor.upgma(dm)

# internal node labels
for idx, clade in enumerate(nj_tree.get_nonterminals()):
    clade.name = f"N{idx}" if idx else None
for idx, clade in enumerate(upgma_tree.get_nonterminals()):
    clade.name = f"U{idx}" if idx else None

nj_newick = os.path.join(OUTDIR, "hla_tree_NJ.newick")
upgma_newick = os.path.join(OUTDIR, "hla_tree_UPGMA.newick")
Phylo.write(nj_tree, nj_newick, "newick")
Phylo.write(upgma_tree, upgma_newick, "newick")
print(f"Saved Newick trees -> {nj_newick}, {upgma_newick}")

# ---------------------------------------------------- 4. draw dendrogram
def draw_tree(tree, title, out_png):
    fig, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    # branch lengths are p-distance (fraction); convert to % for readability
    tree.root.branch_length = 0
    for clade in tree.find_clades():
        if clade.branch_length is not None:
            clade.branch_length *= 100
    Phylo.draw(tree, axes=ax, do_show=False,
               label_colors={"A*01:01:01:02N": "#d62728"},
               show_confidence=False)
    ax.set_xlabel("Genetic distance (1 - %identity, ×100)")
    ax.set_title(title, fontsize=12, fontweight="bold")
    # tighten x range
    xmax = max(c.branch_length or 0 for c in tree.find_clades())
    depth = max(tree.distance(t) for t in tree.get_terminals())
    ax.set_xlim(-depth * 0.02, depth * 1.12)
    for t in tree.get_terminals():
        pass
    fig.savefig(out_png, dpi=200)
    fig.savefig(out_png.replace(".png", ".pdf"))
    plt.close(fig)
    print(f"Saved dendrogram -> {out_png}")

draw_tree(nj_tree, "HLA-A*01:01:01 alleles — Neighbor-Joining tree\n(pairwise p-distance, BLOSUM62 global alignment)",
          os.path.join(OUTDIR, "hla_dendrogram_NJ.png"))
draw_tree(upgma_tree, "HLA-A*01:01:01 alleles — UPGMA tree\n(pairwise p-distance, BLOSUM62 global alignment)",
          os.path.join(OUTDIR, "hla_dendrogram_UPGMA.png"))

print("\nNewick (NJ):")
print(open(nj_newick).read().strip())
