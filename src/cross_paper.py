"""
Cross-paper validation: compare MCR rankings to published feature
importance rankings from NHANES depression papers.
"""

import numpy as np
from scipy.stats import kendalltau, spearmanr


def run_cross_paper_validation(mcr_summary, mcr_df, feature_names,
                                published_rankings=None, top_k=5,
                                verbose=True):
    """
    Compare MCR rankings to published papers.

    Parameters
    ----------
    mcr_summary : dict from compute_mcr
    mcr_df : pd.DataFrame with MCR summary
    feature_names : list of str
    published_rankings : dict of {paper_name: [feature list]}
    top_k : int
    verbose : bool
    """
    from config import PUBLISHED_RANKINGS
    if published_rankings is None:
        published_rankings = PUBLISHED_RANKINGS

    if verbose:
        print("=" * 60)
        print("CROSS-PAPER VALIDATION")
        print("=" * 60)
        print(f"  Papers compared: {list(published_rankings.keys())}")
        print(f"  Top-{top_k} features considered per paper")

    # 1. Identify consensus and contested features
    feature_in_papers = {}
    for feat in feature_names:
        count = sum(1 for ranking in published_rankings.values()
                    if feat in ranking[:top_k])
        feature_in_papers[feat] = count

    n_papers = len(published_rankings)
    consensus = {f for f, c in feature_in_papers.items() if c == n_papers}
    contested = {f for f, c in feature_in_papers.items() if 0 < c < n_papers}

    if verbose:
        print(f"  Consensus features (all papers agree): {consensus}")
        print(f"  Contested features (papers disagree): {contested}")

    # 2. MCR widths for consensus vs contested
    consensus_widths = {f: mcr_summary[f]["MCR_width"] for f in consensus
                        if f in mcr_summary}
    contested_widths = {f: mcr_summary[f]["MCR_width"] for f in contested
                        if f in mcr_summary}

    if verbose:
        if consensus_widths:
            print(f"\n  MCR widths for CONSENSUS features:")
            for f, w in sorted(consensus_widths.items(), key=lambda x: -x[1]):
                print(f"    {f:25s}: {w:.4f}")
        if contested_widths:
            print(f"  MCR widths for CONTESTED features:")
            for f, w in sorted(contested_widths.items(), key=lambda x: -x[1]):
                print(f"    {f:25s}: {w:.4f}")

    # 3. Rank correlations: MCR_mean ranking vs each paper's ranking
    # Our ranking: features sorted by MCR_mean (descending)
    our_ranking = {f: mcr_summary[f]["MCR_mean"] for f in feature_names}

    rank_correlations = {}
    for paper_name, paper_ranking in published_rankings.items():
        # Find shared features
        shared = [f for f in paper_ranking[:top_k] if f in our_ranking]

        if len(shared) < 3:
            rank_correlations[paper_name] = {
                "tau": np.nan, "p_tau": np.nan,
                "rho": np.nan, "n_shared": len(shared),
            }
            continue

        # Rank order in paper (1 = most important)
        paper_ranks = [paper_ranking.index(f) + 1 for f in shared]
        # Our MCR_mean values (higher = more relied upon)
        our_values = [our_ranking[f] for f in shared]

        tau, p_tau = kendalltau(paper_ranks, [-v for v in our_values])
        rho, p_rho = spearmanr(paper_ranks, [-v for v in our_values])

        rank_correlations[paper_name] = {
            "tau": tau, "p_tau": p_tau,
            "rho": rho, "p_rho": p_rho,
            "n_shared": len(shared),
        }

    if verbose:
        print(f"\n  Rank correlations (MCR ranking vs. published):")
        for paper, rc in rank_correlations.items():
            print(f"    {paper:30s}: τ={rc['tau']:.3f} (p={rc['p_tau']:.3f}), "
                  f"ρ={rc.get('rho', np.nan):.3f} (n={rc['n_shared']})")

    # 4. Alternative: MCR_mean vs. # papers citing feature
    mcr_means = [mcr_summary[f]["MCR_mean"] for f in feature_names]
    paper_counts = [feature_in_papers.get(f, 0) for f in feature_names]

    if len(mcr_means) > 3:
        rho_count, p_count = spearmanr(mcr_means, paper_counts)
    else:
        rho_count, p_count = np.nan, np.nan

    if verbose:
        print(f"\n  Alternative: MCR_mean vs. # papers citing feature:")
        print(f"    Spearman ρ = {rho_count:.3f} (p = {p_count:.3f})")

        print(f"\n  Feature MCR vs. paper inclusion (top 10):")
        sorted_feats = sorted(feature_names,
                              key=lambda f: mcr_summary[f]["MCR_mean"],
                              reverse=True)
        for feat in sorted_feats[:10]:
            mc = mcr_summary[feat]["MCR_mean"]
            pc = feature_in_papers.get(feat, 0)
            print(f"    {feat:25s}: MCR_mean={mc:.4f}, "
                  f"in {pc}/{n_papers} papers")

    return {
        "consensus": consensus,
        "contested": contested,
        "consensus_widths": consensus_widths,
        "contested_widths": contested_widths,
        "rank_correlations": rank_correlations,
        "mcr_vs_paper_count": {"rho": rho_count, "p": p_count},
    }
