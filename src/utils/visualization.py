"""
Visualization utilities for VBC reinforcement learning experiments.
Generates publication-quality figures for academic papers.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import os


# Configure matplotlib for publication quality
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)
plt.rcParams['figure.figsize'] = (8, 6)
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['savefig.bbox'] = 'tight'


def plot_outcome_distribution(
    outcomes: Dict[str, int],
    title: str = "Patient Outcomes Distribution",
    save_path: Optional[str] = None
):
    """
    Generate bar chart of patient outcome distribution.
    
    Parameters:
        outcomes: Dictionary mapping outcome types to counts
        title: Figure title
        save_path: Path to save figure (PNG format)
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    outcome_labels = [k.replace('_', ' ').title() for k in outcomes.keys()]
    counts = list(outcomes.values())
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#95a5a6']
    
    ax.bar(outcome_labels, counts, color=colors[:len(counts)], edgecolor='black', linewidth=0.8)
    ax.set_ylabel('Number of Episodes', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Add percentage annotations
    total = sum(counts)
    for i, (label, count) in enumerate(zip(outcome_labels, counts)):
        pct = (count / total * 100) if total > 0 else 0
        ax.text(i, count + max(counts)*0.02, f'{pct:.1f}%', 
                ha='center', fontsize=9, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[Figure] Saved outcome distribution to {save_path}")
    
    plt.close()


def plot_cost_comparison(
    costs: List[float],
    outcomes: List[str],
    baseline_cost: float = 22.5,
    title: str = "Cost Analysis by Outcome",
    save_path: Optional[str] = None
):
    """
    Generate cost distribution analysis with baseline comparison.
    
    Parameters:
        costs: List of episode costs (in $1000s)
        outcomes: Corresponding outcome types
        baseline_cost: Standard practice baseline cost for comparison
        title: Figure title
        save_path: Path to save figure
    """
    df = pd.DataFrame({'Cost': costs, 'Outcome': outcomes})
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Box plot by outcome
    outcome_order = ['successful_discharge', 'mortality', 'premature_discharge', 'max_length']
    outcome_order = [o for o in outcome_order if o in df['Outcome'].unique()]
    
    sns.boxplot(
        data=df, 
        x='Outcome', 
        y='Cost', 
        order=outcome_order,
        ax=ax1,
        palette='Set2'
    )
    ax1.set_xlabel('Outcome', fontsize=11)
    ax1.set_ylabel('Cost ($1000s)', fontsize=11)
    ax1.set_title('Cost Distribution by Outcome', fontsize=11, fontweight='bold')
    ax1.set_xticklabels([o.replace('_', ' ').title() for o in outcome_order], 
                        rotation=15, ha='right', fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    
    # Histogram with baseline
    ax2.hist(costs, bins=30, color='skyblue', edgecolor='black', alpha=0.7, linewidth=0.5)
    ax2.axvline(np.mean(costs), color='red', linestyle='--', linewidth=2, 
                label=f'RL Mean: ${np.mean(costs):.1f}k')
    ax2.axvline(baseline_cost, color='orange', linestyle='--', linewidth=2,
                label=f'Baseline: ${baseline_cost:.1f}k')
    ax2.set_xlabel('Cost ($1000s)', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.set_title('Overall Cost Distribution', fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3)
    
    plt.suptitle(title, fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"[Figure] Saved cost analysis to {save_path}")
    
    plt.close()


def create_report(
    results: Dict[str, Any],
    output_dir: str = 'experiments/figures'
):
    """
    Generate minimal set of figures for publication.
    
    Parameters:
        results: Evaluation results dictionary
        output_dir: Directory to save figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n[Figures] Generating publication figures in {output_dir}/")
    
    eval_results = results.get('evaluation', results)
    
    # Figure 1: Outcome distribution
    if 'outcomes' in eval_results:
        plot_outcome_distribution(
            eval_results['outcomes'],
            save_path=os.path.join(output_dir, 'fig1_outcomes.png')
        )
    
    # Figure 2: Cost analysis (if episode data available)
    if 'episode_costs' in eval_results and 'episode_outcomes' in eval_results:
        plot_cost_comparison(
            eval_results['episode_costs'],
            eval_results['episode_outcomes'],
            save_path=os.path.join(output_dir, 'fig2_costs.png')
        )
    
    print(f"[Figures] Figure generation complete.")
