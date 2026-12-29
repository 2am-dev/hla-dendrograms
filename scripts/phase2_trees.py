#!/usr/bin/env python3
"""
Phase 2: per-locus HLA trees.

Method
------
- Region: class I = exons 2+3 (a1+a2 binding groove, ref[25:206], 181 aa);
  class II = exon 2 (a1/b1 domain, 81-89 aa). Full-length variants for A/B/C.
- Sequences are position-aligned in reference coordinates (gap-free fast route,
  NW star-alignment fallback; DQA1 uses NW projection with insertion columns
  because its lineages carry an exon-2 indel).
- Distances: p-distance (uncorrected) over region columns; X/'-' count as
  mismatches. Computed vectorized via one-hot matmul.
- Tree: Neighbor-Joining (no clock assumption), midpoint-rooted for display
  only. Bootstrap = column resampling x N replicates where N is time-budgeted;
  support shown as % on internal branches.
- Null (N) alleles excluded from trees and listed; identical trimmed
  sequences merged with a full record.

Usage: python phase2_trees.py LOCUS [exon|full]
"""
import sys, os, io, csv, time, pickle, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from Bio import Phylo, Align
from Bio.Phylo.NewickIO import Writer
from skbio import DistanceMatrix
from skbio.tree import nj as skbio_nj

PKL = "/home/z/my-project/data/hla_processed.pkl"
OUT = "/home/z/my-project/download/hla_per_locus"
os.makedirs(OUT, exist_ok=True)

PALETTE = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628",
           "#f781bf", "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3",
           "#a6d854", "#ffd92f", "#b3b3b3", "#8c6d31", "#17becf", "#7f7f7f",
           "#1b9e77", "#d95f02"]

with open(PKL, "rb") as f:
    PROC = pickle.load(f)

# ------------------------------------------------------------- helpers
def encode_matrix(seqs):
    """Encode region sequences as uint8; pad shorter ones with '-' (mismatch)."""
    alphabet = sorted({ch for s in seqs for ch in s} | {"-"})
    code = {ch: i + 1 for i, ch in enumerate(alphabet)}
    W = max(len(s) for s in seqs)
    M = np.zeros((len(seqs), W), dtype=np.uint8)
    for i, s in enumerate(seqs):
        M[i, :len(s)] = [code[ch] for ch in s]
        M[i, len(s):] = code["-"]
    return M, alphabet

def pdist(M):
    """p-distance via one-hot matmul (equal codes match, gaps/X are codes).
    Counts are integers in float32 -> exact symmetrization via G+G.T."""
    n, L = M.shape
    k = int(M.max())
    OH = np.zeros((n, L * k), dtype=np.float32)
    for c in range(1, k + 1):
        mask = (M == c)
        for j in range(L):
            OH[:, j * k + c - 1] = mask[:, j]
    G = OH @ OH.T
    G = (G + G.T) / 2.0                      # exact for integer counts
    D = (1.0 - G / L).astype(np.float64)
    np.fill_diagonal(D, 0.0)
    return np.maximum(D, 0.0)

def sk_tree_clades(T):
    """Internal node -> frozenset of tip names, via iterative post-order."""
    sets = {}
    stack = [(T, False)]
    while stack:
        node, done = stack.pop()
        if node.is_tip():
            sets[id(node)] = frozenset([node.name])
            continue
        if not done:
            stack.append((node, True))
            for ch in node.children:
                stack.append((ch, False))
        else:
            s = frozenset().union(*[sets[id(ch)] for ch in node.children])
            sets[id(node)] = s
    return sets

def build_tree(names, M, n_boot, budget_sec=240):
    t0 = time.time()
    D = pdist(M)
    T = skbio_nj(DistanceMatrix(D, ids=names))
    support = {}
    actual_boot = 0
    if n_boot > 0:
        n, L = M.shape
        counts = defaultdict(int)
        rng = np.random.default_rng(42)
        for b in range(n_boot):
            if time.time() - t0 > budget_sec and b >= 20:
                break
            cols = rng.integers(0, L, L)
            Db = pdist(M[:, cols])
            Tb = skbio_nj(DistanceMatrix(Db, ids=names))
            for s in sk_tree_clades(Tb).values():
                counts[s] += 1
            actual_boot = b + 1
        sup = {s: 100 * c / max(actual_boot, 1) for s, c in counts.items()}
        support = sup
    return T, support, actual_boot

def skbio_to_newick(T, support):
    """Iterative post-order Newick; support % as internal labels, 0 if the clade
    was never seen in a bootstrap replicate. Labels quoted (contain ':')."""
    sets = sk_tree_clades(T)
    has_support = bool(support)
    out = {}
    stack = [(T, False)]
    while stack:
        node, done = stack.pop()
        if not done:
            stack.append((node, True))
            for ch in node.children:
                stack.append((ch, False))
            continue
        parts = []
        for ch in node.children:
            s = f"'{ch.name}'" if ch.is_tip() else out.pop(id(ch))
            ln = f":{ch.length:.6f}" if ch.length is not None else ""
            parts.append(s + ln)
        if has_support:
            label = f"{support.get(sets[id(node)], 0.0):.0f}"
        else:
            label = ""
        ln = f":{node.length:.6f}" if node.length is not None else ""
        out[id(node)] = f"({','.join(parts)}){label}{ln}"
    return out[id(T)] + ";"

def make_figure(newick, out_pdf, out_png, title, leaf_color, label_fs, leaf_in):
    t = Phylo.read(io.StringIO(newick), "newick")
    try:
        t.root_at_midpoint()
    except Exception:
        pass
    for clade in t.find_clades():
        if not clade.is_terminal() and clade.name and re.fullmatch(r"\d+", clade.name):
            clade.confidence = float(clade.name)
            clade.name = None
    n = t.count_terminals()
    h = min(leaf_in * n + 2, 190)
    fig, ax = plt.subplots(figsize=(11, h), constrained_layout=True)
    Phylo.draw(t, axes=ax, do_show=False, show_confidence=True,
               label_colors={nm: leaf_color(nm) for nm in
                             [c.name for c in t.get_terminals()]},
               label_func=lambda c: (c.name or "") if c.is_terminal() else "")
    for txt in ax.texts:                    # leaf labels + confidence values only
        txt.set_fontsize(label_fs)
    ax.set_xlabel("p-distance (region columns)")
    ax.set_title(title, fontsize=9)
    fig.savefig(out_pdf)
    if out_png:
        fig.savefig(out_png, dpi=150)
    plt.close(fig)

def itol_colors(path, names, color_fn):
    with open(path, "w") as f:
        f.write("TREE_COLORS\nSEPARATOR SPACE\nDATA\n")
        for nm in names:
            f.write(f"{nm} label {color_fn(nm)}\n")

def write_merges(path, uniq, extra_note=""):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["representative_allele", "n_merged", "merged_alleles"])
        for rep, seq, names in uniq:
            w.writerow([rep, len(names), ";".join(sorted(names))])

def write_excluded(path, d):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["allele", "reason"])
        for a in d.get("map_fail", []):
            w.writerow([a, "unmappable/indel vs reference (no gap-free region extract)"])
        for a in d.get("no_cover", []):
            w.writerow([a, "region not covered by sequence"])
        for a in d.get("nulls", []):
            w.writerow([a, "null allele (N) - excluded from tree, listed"])

def first_field_color(name):
    try:
        ff = int(name.split(":")[0].split("*")[1])
    except Exception:
        ff = 0
    return PALETTE[ff % len(PALETTE)]

# ------------------------------------------------------------- DQA1 projection
def parse_locus_recs(gene):
    allele_re = re.compile(r"HLA:(HLA\d+)\s+(\S+)")
    recs = []
    header, chunks = None, []
    def flush():
        m = allele_re.match(header)
        if m and m.group(2).split("*")[0] == gene:
            recs.append((m.group(2), "".join(chunks)))
    with open("/home/z/my-project/upload/hla_prot.fasta") as f:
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
    return recs

def dqa1_rows():
    gene = "DQA1"
    d = PROC[gene]
    ref, ref_name = d["ref"], d["ref_name"]
    rs, re_ = d["region"]
    aligner = Align.PairwiseAligner(mode="global",
                                    substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
                                    open_gap_score=-11, extend_gap_score=-1)
    recs = parse_locus_recs(gene)
    base = {c: [] for c in range(rs, re_)}       # ref col -> char rows
    inserts = defaultdict(list)                  # after ref col -> [(name, ins_str)]
    rows_raw = []                                 # (allele, base_chars, insert_map)
    nulls, uncovered = [], []
    for a, s in recs:
        if a.endswith("N"):
            nulls.append(a)
            continue
        aln = aligner.align(ref, s)[0]
        # walk the alignment; ref col -> seq col; record insertions
        colmap, insmap = {}, {}
        r_al, s_al = aln.aligned
        for (r0, r1), (s0, s1) in zip(r_al, s_al):
            for k in range(r1 - r0):
                colmap[r0 + k] = s0 + k
        # insertions: gaps in ref between blocks
        for bi in range(len(r_al) - 1):
            gap_start, gap_end = r_al[bi][1], r_al[bi + 1][0]
            if gap_start == gap_end:               # insertion in seq after ref col gap_start-1
                ins_pos = gap_start - 1
                ins_str = s[s_al[bi][1]: s_al[bi + 1][0]]
                if ins_str:
                    insmap[ins_pos] = ins_str
        if not all(c in colmap for c in range(rs, re_)):
            uncovered.append(a)
            continue
        chars = [s[colmap[c]] for c in range(rs, re_)]
        rows_raw.append((a, "".join(chars), dict(insmap)))
    # insertion column widths
    width = {}
    for a, chars, im in rows_raw:
        for pos, st in im.items():
            width[pos] = max(width.get(pos, 0), len(st))
    rows = []
    for a, chars, im in rows_raw:
        row = ""
        for c in range(rs, re_):
            row += chars[c - rs]
            w = width.get(c)
            if w:
                ins = im.get(c, "")
                row += ins + "-" * (w - len(ins))
        rows.append((a, row))
    return rows, nulls, uncovered, ref_name, (rs, re_)

# ------------------------------------------------------------- main
def run(gene, variant):
    d = PROC[gene]
    if variant == "exon":
        if gene == "DQA1":
            rows, nulls, uncovered, ref_name, (rs, re_) = dqa1_rows()
            groups = defaultdict(list)
            for a, row in rows:
                groups[row].append(a)
            uniq = sorted([(sorted(v)[0], k, v) for k, v in groups.items()],
                          key=lambda x: x[0])
            excl = {"map_fail": [], "no_cover": uncovered, "nulls": nulls}
            region_note = f"ref[{rs}:{re_}] star-projected with insertion columns"
            label = "exon2"
        else:
            uniq = d["uniq"]
            excl = {"map_fail": d["map_fail"], "no_cover": d["no_cover"], "nulls": d["nulls"]}
            rs, re_ = d["region"]
            region_note = f"ref[{rs}:{re_}]"
            label = "exon23" if gene in ("A", "B", "C") else "exon2"
    else:
        assert gene in ("A", "B", "C") and variant == "full"
        ref_len = len(d["ref"])
        # full-length common span = the reference span; truncate C-terminal
        # extensions, pad the rare shorter-than-ref fulls with '-'
        uniq = [(rep, seq[:ref_len], names) for rep, seq, names in d["full_uniq"]]
        excl = {"map_fail": [], "no_cover": [], "nulls": []}
        region_note = f"full-length precursor, ref span {ref_len} aa"
        label = "full"

    names = [u[0] for u in uniq]
    seqs = [u[1] for u in uniq]
    n = len(names)
    M, alphabet = encode_matrix(seqs)
    print(f"{gene} {variant}: n_unique={n}, cols={M.shape[1]}, alphabet={''.join(alphabet)}")

    n_boot = 100 if n <= 2200 else 0
    if variant == "full":
        n_boot = 0
    T, support, actual = build_tree(names, M, n_boot)
    newick = skbio_to_newick(T, support)

    stem = f"{OUT}/hla_{gene}_{label}"
    with open(stem + ".newick", "w") as f:
        f.write(newick + "\n")
    write_merges(stem + "_merged_alleles.csv", uniq)
    write_excluded(stem + "_excluded.csv", excl)
    itol_colors(stem + "_iTOL_colors.txt", names, first_field_color)

    leaf_in = 0.03 if n > 2000 else (0.06 if n > 500 else 0.15)
    fs = 2.5 if n > 2000 else (3.5 if n > 500 else 7)
    title = (f"HLA-{gene}, {label} region ({region_note}) - {n} unique sequences\n"
             f"Neighbor-Joining, p-distance; midpoint-rooted for display only"
             + (f"; bootstrap support %, {actual} replicates" if support else
                "; no bootstrap (n too large for this environment)"))
    make_figure(newick, stem + ".pdf", stem + ".png" if n <= 250 else None,
                title, first_field_color, fs, leaf_in)
    print(f"  -> {stem}.newick/.pdf, boot={actual}")
    return dict(gene=gene, variant=variant, label=label, n=n,
                boot=actual, region=region_note,
                n_nulls=len(excl["nulls"]), n_excl=len(excl["map_fail"]) + len(excl["no_cover"]))

if __name__ == "__main__":
    results = []
    todo = [("A", "exon"), ("B", "exon"), ("C", "exon"),
            ("A", "full"), ("B", "full"), ("C", "full"),
            ("DRB1", "exon"), ("DQB1", "exon"), ("DQA1", "exon"),
            ("DPA1", "exon"), ("DPB1", "exon")]
    if len(sys.argv) > 1:
        todo = [t for t in todo if t[0] in sys.argv[1:]]
    for gene, variant in todo:
        results.append(run(gene, variant))
    # append-mode summary (runs are split across invocations)
    rows = {}
    summary_path = f"{OUT}/summary_trees.csv"
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            for r in csv.DictReader(f):
                rows[(r["gene"], r["variant"])] = r
    for r in results:
        rows[(r["gene"], r["variant"])] = r
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        for r in rows.values():
            w.writerow(r)
    print("\nSUMMARY:")
    for r in results:
        print(r)
