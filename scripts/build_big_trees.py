#!/usr/bin/env python3
"""
Build dendrograms for the full IPD-IMGT/HLA protein database (46,406 alleles).

Trees produced
--------------
1. Locus-level overview (26 leaves)  - Needleman-Wunsch pairwise identity (BLOSUM62)
                                        + Neighbor-Joining (Biopython). Readable PNG/PDF.
2. 1-field allele-group tree (~2.4K) - 5-mer cosine distance + UPGMA (scipy average
                                        linkage). PDF (vector) + Newick + iTOL files.
3. HLA-A 2-field allele tree (~5.9K) - same scalable method. PDF + Newick + iTOL.

Labels in Newick are quoted because HLA names contain ':' (branch-length separator).
"""
import sys, pickle, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import Counter

from Bio import Align
from Bio.Phylo.TreeConstruction import DistanceMatrix, DistanceTreeConstructor
import Bio.Phylo as Phylo
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_distances

OUT = "/home/z/my-project/download"
DATA = "/home/z/my-project/data"

with open(f"{DATA}/hla_groups.pkl", "rb") as f:
    G = pickle.load(f)
groups2, groups1, members2, per_gene = G["groups2"], G["groups1"], G["members2"], G["per_gene"]

# ---------------------------------------------------------------- helpers
FAMILY = {}
for locus in per_gene:
    if locus in ("A", "B", "C", "E", "F", "G"):
        FAMILY[locus] = "Class I (A/B/C/E/F/G)"
    elif locus in ("MICA", "MICB", "HFE"):
        FAMILY[locus] = "Class I-related (MICA/MICB/HFE)"
    elif locus in ("TAP1", "TAP2"):
        FAMILY[locus] = "Antigen processing (TAP1/2)"
    else:
        FAMILY[locus] = "Class II (DR/DQ/DP/DM/DO)"

FAM_COLORS = {
    "Class I (A/B/C/E/F/G)": "#d62728",
    "Class I-related (MICA/MICB/HFE)": "#2ca02c",
    "Antigen processing (TAP1/2)": "#9467bd",
    "Class II (DR/DQ/DP/DM/DO)": "#1f77b4",
}
def locus_of(name): return name.split("*")[0]
def fam_of(name): return FAMILY[locus_of(name)]

def kmer_linkage(names, seqs, k=5):
    """5-mer count vectors -> cosine distance -> average linkage (UPGMA)."""
    vec = CountVectorizer(analyzer="char", ngram_range=(k, k), lowercase=False, dtype=np.float64)
    X = vec.fit_transform(seqs)
    D = cosine_distances(X)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    return Z

def linkage_to_newick(Z, labels):
    """Iterative post-order Newick conversion (labels quoted — they contain ':')."""
    n = len(labels)
    height = [0.0] * n + [float(r[2]) for r in Z]
    children = {n + k: (int(r[0]), int(r[1])) for k, r in enumerate(Z)}
    root = n + len(Z) - 1
    stack, out = [(root, False)], {}
    while stack:
        node, done = stack.pop()
        if node < n:
            continue
        if not done:
            stack.append((node, True))
            stack.append((children[node][0], False))
            stack.append((children[node][1], False))
        else:
            c1, c2 = children[node]
            s1 = f"'{labels[c1]}'" if c1 < n else out.pop(c1)
            s2 = f"'{labels[c2]}'" if c2 < n else out.pop(c2)
            out[node] = f"({s1}:{height[node]-height[c1]:.6f},{s2}:{height[node]-height[c2]:.6f})"
    return out[root] + ";"

def itol_tree_colors(path, labels, color_fn):
    with open(path, "w") as f:
        f.write("TREE_COLORS\nSEPARATOR SPACE\nDATA\n")
        for lab in labels:
            f.write(f"{lab} label {color_fn(lab)}\n")

def majority_color_per_node(Z, n_leaves, leaf_colors):
    """For an overview (no-label) dendrogram: color each branch by the majority family of its leaves."""
    fams = {}                                   # node -> Counter
    for i in range(n_leaves):
        fams[i] = Counter({leaf_colors[i]: 1})
    for k, row in enumerate(Z):
        node = n_leaves + k
        c = fams[int(row[0])] + fams[int(row[1])]
        fams[node] = c
    return fams

# ================================================================ TREE 1
print("=" * 60, "\nTREE 1: locus-level overview (alignment-based NJ)\n", "=" * 60)
loci = sorted(per_gene, key=lambda g: -per_gene[g])
loci_rep = {}
for g in loci:
    cands = [s for k, s in groups1.items() if locus_of(k) == g]
    loci_rep[g] = max(cands, key=len)

aligner = Align.PairwiseAligner(mode="global",
                               substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
                               open_gap_score=-11, extend_gap_score=-1)
def nw_identity(s1, s2):
    a = aligner.align(s1, s2)[0]
    x, y = a[0], a[1]
    m = sum(1 for p, q in zip(x, y) if p == q and p != "-")
    cols = sum(1 for p, q in zip(x, y) if not (p == "-" and q == "-"))
    return m / cols if cols else 0.0

n1 = len(loci)
ids = np.eye(n1)
for i in range(n1):
    for j in range(i + 1, n1):
        p = nw_identity(loci_rep[loci[i]], loci_rep[loci[j]])
        ids[i, j] = ids[j, i] = p
dm = DistanceMatrix(names=loci, matrix=[[1 - ids[i, j] for j in range(i + 1)] for i in range(n1)])
tj = DistanceTreeConstructor().nj(dm)
tu = DistanceTreeConstructor().upgma(dm)
Phylo.write(tj, f"{OUT}/hla_db_loci_tree_NJ.newick", "newick")
Phylo.write(tu, f"{OUT}/hla_db_loci_tree_UPGMA.newick", "newick")

fig, ax = plt.subplots(figsize=(10, 7.5), constrained_layout=True)
for clade in tj.find_clades():
    if clade.branch_length is not None:
        clade.branch_length *= 100
label_colors = {loc: FAM_COLORS[FAMILY[loc]] for loc in loci}
Phylo.draw(tj, axes=ax, do_show=False, show_confidence=False, label_colors=label_colors)
ax.set_xlabel("Genetic distance (1 - %identity, x100)")
ax.set_title("IPD-IMGT/HLA protein database - 26 HLA loci\n(Neighbor-Joining, one longest representative protein per locus; 46,406 alleles total)",
             fontsize=11, fontweight="bold")
import matplotlib.patches as mpatches
handles = [mpatches.Patch(color=c, label=f) for f, c in FAM_COLORS.items()]
ax.legend(handles=handles, loc="lower right", fontsize=8, framealpha=0.9)
fig.savefig(f"{OUT}/hla_db_loci_overview_NJ.png", dpi=200)
fig.savefig(f"{OUT}/hla_db_loci_overview_NJ.pdf")
plt.close(fig)
print("saved hla_db_loci_overview_NJ.png/pdf + 2 newicks")

with open(f"{OUT}/hla_db_loci_distance_matrix.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow([""] + loci)
    for i, loc in enumerate(loci):
        w.writerow([loc] + [f"{1-ids[i,j]:.4f}" for j in range(n1)])

# ================================================================ TREE 2
print("=" * 60, "\nTREE 2: all allele groups at 1-field level (UPGMA, k-mer)\n", "=" * 60)
names1 = sorted(groups1, key=lambda k: (FAMILY[locus_of(k)], locus_of(k), k))
excl1 = [k for k in names1 if len(groups1[k]) < 100]
names1 = [k for k in names1 if len(groups1[k]) >= 100]
print(f"groups kept: {len(names1)}, excluded (<100 aa partials): {len(excl1)} -> {excl1[:10]}...")
seqs1 = [groups1[k] for k in names1]
Z2 = kmer_linkage(names1, seqs1)
with open(f"{OUT}/hla_db_allele_groups.newick", "w") as f:
    f.write(linkage_to_newick(Z2, names1) + "\n")
itol_tree_colors(f"{OUT}/hla_db_allele_groups_iTOL_colors.txt", names1,
                 lambda lab: FAM_COLORS[FAMILY[locus_of(lab)]])
print("saved newick + iTOL colors")

# labeled PDF (vector, zoomable)
h_in = len(names1) * 0.045 + 2
fig, ax = plt.subplots(figsize=(14, min(h_in, 190)), constrained_layout=True)
dendrogram(Z2, labels=names1, orientation="right", ax=ax,
           link_color_func=lambda k: "#555555", leaf_font_size=3.2)
for tick, lab in zip(ax.get_yticklabels(), names1):
    tick.set_color(FAM_COLORS[FAMILY[locus_of(lab)]]); tick.set_fontsize(3.2)
ax.set_xlabel("5-mer cosine distance (UPGMA)")
ax.set_title(f"All {len(names1)} HLA allele groups (1-field level, e.g. A*01, B*07)\nlabels colored by gene family - zoom into the PDF to read", fontsize=9)
fig.savefig(f"{OUT}/hla_db_allele_groups_tree.pdf")
plt.close(fig)

# no-label overview PNG, branches colored by majority family
leaf_fams = [fam_of(k) for k in names1]
fams = majority_color_per_node(Z2, len(names1), leaf_fams)
def node_color(k):
    c = fams[k]; return FAM_COLORS[c.most_common(1)[0][0]]
fig, ax = plt.subplots(figsize=(10, 40), constrained_layout=True)
dendrogram(Z2, no_labels=True, orientation="right", ax=ax,
           link_color_func=node_color)
ax.set_xlabel("5-mer cosine distance (UPGMA)")
ax.set_title("Whole-database overview - 1-field allele groups, branch color = majority gene family", fontsize=9)
fig.savefig(f"{OUT}/hla_db_allele_groups_overview.png", dpi=110)
plt.close(fig)
print("saved hla_db_allele_groups_tree.pdf + overview.png")

# ================================================================ TREE 3
print("=" * 60, "\nTREE 3: HLA-A, all 2-field allele groups (UPGMA, k-mer)\n", "=" * 60)
namesA = sorted(k for k in groups2 if locus_of(k) == "A")
exclA = [k for k in namesA if len(groups2[k]) < 100]
namesA = [k for k in namesA if len(groups2[k]) >= 100]
print(f"HLA-A groups kept: {len(namesA)}, excluded (<100 aa): {len(exclA)}")
seqsA = [groups2[k] for k in namesA]
ZA = kmer_linkage(namesA, seqsA)
with open(f"{OUT}/hla_A_locus_groups.newick", "w") as f:
    f.write(linkage_to_newick(ZA, namesA) + "\n")

firstfields = sorted({k.split(":")[0] for k in namesA}, key=lambda s: int(s.split("*")[1]))
cmap = plt.cm.tab20(np.linspace(0, 1, 20))
ff_color = {ff: matplotlib.colors.to_hex(cmap[i % 20]) for i, ff in enumerate(firstfields)}
itol_tree_colors(f"{OUT}/hla_A_locus_groups_iTOL_colors.txt", namesA,
                 lambda lab: ff_color[lab.split(":")[0]])
print("saved newick + iTOL colors")

h_in = len(namesA) * 0.026 + 2
fig, ax = plt.subplots(figsize=(12, min(h_in, 190)), constrained_layout=True)
dendrogram(ZA, labels=namesA, orientation="right", ax=ax,
           link_color_func=lambda k: "#555555", leaf_font_size=2.4)
for tick, lab in zip(ax.get_yticklabels(), namesA):
    tick.set_color(ff_color[lab.split(":")[0]]); tick.set_fontsize(2.4)
ax.set_xlabel("5-mer cosine distance (UPGMA)")
ax.set_title(f"HLA-A locus - all {len(namesA)} allele groups (2-field, e.g. A*01:01)\nlabels colored by first field - zoom into the PDF to read", fontsize=8)
fig.savefig(f"{OUT}/hla_A_locus_groups_tree.pdf")
plt.close(fig)

leafA = [ff_color[k.split(":")[0]] for k in namesA]
famsA = majority_color_per_node(ZA, len(namesA), leafA)
fig, ax = plt.subplots(figsize=(10, 60), constrained_layout=True)
dendrogram(ZA, no_labels=True, orientation="right", ax=ax,
           link_color_func=lambda k: famsA[k].most_common(1)[0][0])
ax.set_title("HLA-A overview - branch color = majority first-field group (A*01, A*02, ...)", fontsize=9)
ax.set_xlabel("5-mer cosine distance (UPGMA)")
fig.savefig(f"{OUT}/hla_A_locus_groups_overview.png", dpi=100)
plt.close(fig)
print("saved hla_A_locus_groups_tree.pdf + overview.png")

# ================================================================ composition CSV
with open(f"{OUT}/hla_db_composition.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["locus", "family", "alleles", "allele_groups_2field", "first_field_groups"])
    g2c, g1c = Counter(locus_of(k) for k in groups2), Counter(locus_of(k) for k in groups1)
    for g in sorted(per_gene, key=lambda x: -per_gene[x]):
        w.writerow([g, FAMILY[g], per_gene[g], g2c[g], g1c[g]])
print("saved hla_db_composition.csv")
print("ALL DONE")
