"""
CellChat Ligand-Receptor Pair Database for T1D.

Curated set of validated ligand-receptor pairs relevant to
immune cell → beta cell communication in Type 1 Diabetes.

Sources:
- CellChat database (Jin et al., 2021)
- NicheNet (Browaeys et al., 2020)
- T1D immunology literature
"""

# ============================================================================
# Validated Ligand-Receptor Pairs
# Format: (ligand_gene, receptor_gene, pathway_name)
# ============================================================================

LIGAND_RECEPTOR_PAIRS = [
    # --- TNF signaling (pro-inflammatory, drives beta cell death) ---
    ("TNF",   "TNFRSF1A",  "TNF_signaling"),       # TNF-α → TNFR1
    ("TNF",   "TNFRSF1B",  "TNF_signaling"),       # TNF-α → TNFR2
    ("TNFSF10", "TNFRSF10A", "TRAIL_signaling"),   # TRAIL → DR4
    ("TNFSF10", "TNFRSF10B", "TRAIL_signaling"),   # TRAIL → DR5

    # --- Interferon signaling (key in T1D autoimmunity) ---
    ("IFNG",  "IFNGR1",    "IFN_gamma_signaling"),  # IFN-γ → IFNGR1
    ("IFNG",  "IFNGR2",    "IFN_gamma_signaling"),  # IFN-γ → IFNGR2
    ("IFNB1", "IFNAR1",    "IFN_beta_signaling"),   # IFN-β → IFNAR1
    ("IFNA1", "IFNAR2",    "IFN_alpha_signaling"),  # IFN-α → IFNAR2

    # --- Interleukin signaling ---
    ("IL1B",  "IL1R1",     "IL1_signaling"),         # IL-1β → IL-1R1
    ("IL1B",  "IL1R2",     "IL1_signaling"),         # IL-1β → IL-1R2
    ("IL6",   "IL6R",      "IL6_signaling"),         # IL-6 → IL-6R
    ("IL2",   "IL2RA",     "IL2_signaling"),         # IL-2 → IL-2Rα
    ("IL10",  "IL10RA",    "IL10_signaling"),        # IL-10 → IL-10R (anti-inflam.)
    ("IL17A", "IL17RA",    "IL17_signaling"),        # IL-17A → IL-17RA
    ("IL21",  "IL21R",     "IL21_signaling"),        # IL-21 → IL-21R (T cell help)

    # --- Chemokine signaling (immune cell recruitment) ---
    ("CXCL10", "CXCR3",   "CXCL10_signaling"),     # CXCL10 → CXCR3
    ("CXCL9",  "CXCR3",   "CXCL9_signaling"),      # CXCL9 → CXCR3
    ("CCL5",   "CCR5",    "CCL5_signaling"),         # CCL5/RANTES → CCR5
    ("CCL2",   "CCR2",    "CCL2_signaling"),         # CCL2/MCP-1 → CCR2
    ("CCL3",   "CCR1",    "CCL3_signaling"),         # CCL3/MIP-1α → CCR1
    ("CCL4",   "CCR5",    "CCL4_signaling"),         # CCL4/MIP-1β → CCR5

    # --- Fas/FasL (apoptosis induction) ---
    ("FASLG", "FAS",      "FAS_signaling"),          # FasL → Fas (direct killing)

    # --- Granzyme/Perforin (cytotoxic killing) ---
    ("GZMB",  "FAS",      "Cytotoxic_signaling"),   # Granzyme B (indirect)
    ("PRF1",  "FAS",      "Cytotoxic_signaling"),   # Perforin (indirect)

    # --- TGF-beta signaling (regulatory/suppressive) ---
    ("TGFB1", "TGFBR1",   "TGFB_signaling"),       # TGF-β1 → TGF-βR1
    ("TGFB1", "TGFBR2",   "TGFB_signaling"),       # TGF-β1 → TGF-βR2

    # --- MHC/Antigen Presentation ---
    ("HLA-A",   "CD8A",   "MHC_I_presentation"),    # MHC-I → CD8 (T cell recognition)
    ("HLA-B",   "CD8A",   "MHC_I_presentation"),
    ("HLA-DRA", "CD4",    "MHC_II_presentation"),   # MHC-II → CD4 (T cell recognition)

    # --- Co-stimulatory/inhibitory ---
    ("CD80",  "CD28",     "Costimulatory"),          # B7-1 → CD28
    ("CD86",  "CD28",     "Costimulatory"),          # B7-2 → CD28
    ("CD274", "PDCD1",    "PD1_PDL1"),              # PD-L1 → PD-1 (checkpoint)

    # --- Galectin signaling ---
    ("LGALS9", "HAVCR2",  "Galectin_signaling"),    # Galectin-9 → TIM-3

    # --- VEGF signaling (islet vascularization) ---
    ("VEGFA", "FLT1",     "VEGF_signaling"),         # VEGF-A → VEGFR1
    ("VEGFA", "KDR",      "VEGF_signaling"),         # VEGF-A → VEGFR2
]


def get_lr_pairs():
    """Return list of (ligand, receptor, pathway) tuples."""
    return LIGAND_RECEPTOR_PAIRS


def get_lr_pairs_as_dict():
    """Return dict mapping pathway → list of (ligand, receptor) pairs."""
    pathways = {}
    for lig, rec, pathway in LIGAND_RECEPTOR_PAIRS:
        if pathway not in pathways:
            pathways[pathway] = []
        pathways[pathway].append((lig, rec))
    return pathways


def get_unique_ligands():
    """Return set of all unique ligand genes."""
    return list(set(lr[0] for lr in LIGAND_RECEPTOR_PAIRS))


def get_unique_receptors():
    """Return set of all unique receptor genes."""
    return list(set(lr[1] for lr in LIGAND_RECEPTOR_PAIRS))


def get_all_lr_genes():
    """Return set of all genes involved in LR pairs."""
    genes = set()
    for lig, rec, _ in LIGAND_RECEPTOR_PAIRS:
        genes.add(lig)
        genes.add(rec)
    return list(genes)


def check_coexpression(ligand_expr, receptor_expr, threshold=1.0):
    """
    Check if a ligand-receptor pair is co-expressed above threshold.

    Args:
        ligand_expr: Expression level of ligand in immune cell
        receptor_expr: Expression level of receptor in beta cell
        threshold: Minimum expression threshold

    Returns:
        (bool, float): (is_coexpressed, edge_weight)
    """
    is_coexpressed = (ligand_expr > threshold) and (receptor_expr > threshold)
    weight = ligand_expr * receptor_expr if is_coexpressed else 0.0
    return is_coexpressed, weight


if __name__ == "__main__":
    print(f"Total LR pairs: {len(LIGAND_RECEPTOR_PAIRS)}")
    print(f"Unique ligands: {len(get_unique_ligands())}")
    print(f"Unique receptors: {len(get_unique_receptors())}")
    print(f"\nPathways:")
    for pathway, pairs in get_lr_pairs_as_dict().items():
        print(f"  {pathway}: {len(pairs)} pairs")
