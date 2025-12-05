"""
Visualization Tools for VBC RL Analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional
import os


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def plot_training_metrics(
    log_dir: str,
    save_path: Optional[str] = None
):
    """
    Plot training metrics from tensorboard logs
    
    Args:
        log_dir: Directory containing tensorboard logs
        save_path: Optional path to save figure
    """
    # This would typically parse tensorboard logs
    # For now, create a placeholder
    print(f"To view training metrics, run:")
    print(f"  tensorboard --logdir {log_dir}")


def plot_outcome_distribution(
    outcomes: Dict[str, int],
    title: str = "Patient Outcomes Distribution",
    save_path: Optional[str] = None
):
    """
    Plot distribution of patient outcomes
    
    Args:
        outcomes: Dictionary with outcome counts
        title: Plot title
        save_path: Optional path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    outcome_labels = [k.replace('_', ' ').title() for k in outcomes.keys()]
    counts = list(outcomes.values())
    colors = ['#2ecc71', '#e74c3c', '#f39c12', '#95a5a6']
    
    ax.bar(outcome_labels, counts, color=colors[:len(counts)])
    ax.set_ylabel('Number of Episodes', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # Add percentage labels
    total = sum(counts)
    for i, (label, count) in enumerate(zip(outcome_labels, counts)):
        pct = (count / total * 100) if total > 0 else 0
        ax.text(i, count + max(counts)*0.02, f'{pct:.1f}%', 
                ha='center', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_cost_analysis(
    costs: List[float],
    outcomes: List[str],
    title: str = "Cost Analysis by Outcome",
    save_path: Optional[str] = None
):
    """
    Plot cost distribution by outcome type
    
    Args:
        costs: List of episode costs
        outcomes: List of corresponding outcomes
        title: Plot title
        save_path: Optional path to save figure
    """
    df = pd.DataFrame({'Cost': costs, 'Outcome': outcomes})
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Box plot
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
    ax1.set_xlabel('Outcome', fontsize=12)
    ax1.set_ylabel('Cost ($k)', fontsize=12)
    ax1.set_title('Cost Distribution by Outcome', fontsize=12, fontweight='bold')
    ax1.set_xticklabels([o.replace('_', ' ').title() for o in outcome_order], rotation=15)
    
    # Histogram
    ax2.hist(costs, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
    ax2.axvline(np.mean(costs), color='red', linestyle='--', linewidth=2, label=f'Mean: ${np.mean(costs):.1f}k')
    ax2.axvline(np.median(costs), color='green', linestyle='--', linewidth=2, label=f'Median: ${np.median(costs):.1f}k')
    ax2.set_xlabel('Cost ($k)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Overall Cost Distribution', fontsize=12, fontweight='bold')
    ax2.legend()
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_episode_trajectory(
    episode_history: List[Dict],
    title: str = "Episode Trajectory",
    save_path: Optional[str] = None
):
    """
    Plot severity and cost progression over an episode
    
    Args:
        episode_history: List of states from episode
        title: Plot title
        save_path: Optional path to save figure
    """
    days = [s['day'] for s in episode_history]
    severity = [s['severity'] for s in episode_history]
    cumulative_cost = np.cumsum([s['cost'] for s in episode_history])
    actions = [s['action'] for s in episode_history]
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    
    # Severity over time
    ax1.plot(days, severity, marker='o', linewidth=2, markersize=6, color='#e74c3c')
    ax1.fill_between(days, severity, alpha=0.3, color='#e74c3c')
    ax1.axhline(y=3, color='green', linestyle='--', label='Safe Discharge Threshold', alpha=0.7)
    ax1.set_ylabel('Severity Score', fontsize=12)
    ax1.set_title('Patient Severity Over Time', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Cumulative cost
    ax2.plot(days, cumulative_cost, marker='s', linewidth=2, markersize=6, color='#3498db')
    ax2.fill_between(days, cumulative_cost, alpha=0.3, color='#3498db')
    ax2.set_ylabel('Cumulative Cost ($k)', fontsize=12)
    ax2.set_title('Cost Accumulation', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Actions taken
    action_map = {
        'discharge': 0,
        'monitoring': 1,
        'diagnostics': 2,
        'conservative_treatment': 3,
        'aggressive_treatment': 4,
        'icu_admission': 5
    }
    action_values = [action_map.get(a, 0) for a in actions]
    
    colors_map = {
        0: '#95a5a6', 1: '#3498db', 2: '#9b59b6',
        3: '#f39c12', 4: '#e67e22', 5: '#e74c3c'
    }
    colors = [colors_map[v] for v in action_values]
    
    ax3.scatter(days, action_values, c=colors, s=100, marker='o', edgecolors='black')
    ax3.set_xlabel('Day', fontsize=12)
    ax3.set_ylabel('Action', fontsize=12)
    ax3.set_yticks(range(6))
    ax3.set_yticklabels(list(action_map.keys()), fontsize=9)
    ax3.set_title('Actions Taken', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='x')
    
    plt.suptitle(title, fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_action_distribution(
    episode_histories: List[List[Dict]],
    title: str = "Action Distribution Across Episodes",
    save_path: Optional[str] = None
):
    """
    Plot distribution of actions taken across multiple episodes
    
    Args:
        episode_histories: List of episode histories
        title: Plot title
        save_path: Optional path to save figure
    """
    action_counts = {}
    
    for episode in episode_histories:
        for state in episode:
            action = state['action']
            action_counts[action] = action_counts.get(action, 0) + 1
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    actions = list(action_counts.keys())
    counts = list(action_counts.values())
    colors = ['#95a5a6', '#3498db', '#9b59b6', '#f39c12', '#e67e22', '#e74c3c']
    
    bars = ax.bar(actions, counts, color=colors[:len(actions)])
    ax.set_xlabel('Action', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticklabels(actions, rotation=15, ha='right')
    
    # Add percentage labels
    total = sum(counts)
    for bar, count in zip(bars, counts):
        height = bar.get_height()
        pct = (count / total * 100) if total > 0 else 0
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{pct:.1f}%', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def plot_comparison(
    results: List[Dict[str, Any]],
    save_path: Optional[str] = None
):
    """
    Compare multiple agent results
    
    Args:
        results: List of result dictionaries from different agents
        save_path: Optional path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    algorithms = [r.get('algorithm', f"Agent {i}") for i, r in enumerate(results)]
    
    # Mean rewards
    rewards = [r['evaluation']['mean_reward'] for r in results]
    axes[0, 0].bar(algorithms, rewards, color='#3498db')
    axes[0, 0].set_ylabel('Mean Reward', fontsize=12)
    axes[0, 0].set_title('Mean Reward Comparison', fontsize=12, fontweight='bold')
    
    # Success rates
    success_rates = [r['evaluation']['success_rate'] * 100 for r in results]
    axes[0, 1].bar(algorithms, success_rates, color='#2ecc71')
    axes[0, 1].set_ylabel('Success Rate (%)', fontsize=12)
    axes[0, 1].set_title('Success Rate Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].axhline(y=50, color='red', linestyle='--', alpha=0.5)
    
    # Mean costs
    costs = [r['evaluation']['mean_cost'] for r in results]
    axes[1, 0].bar(algorithms, costs, color='#e67e22')
    axes[1, 0].set_ylabel('Mean Cost ($k)', fontsize=12)
    axes[1, 0].set_title('Mean Cost Comparison', fontsize=12, fontweight='bold')
    
    # Mortality rates
    mortality_rates = [r['evaluation']['mortality_rate'] * 100 for r in results]
    axes[1, 1].bar(algorithms, mortality_rates, color='#e74c3c')
    axes[1, 1].set_ylabel('Mortality Rate (%)', fontsize=12)
    axes[1, 1].set_title('Mortality Rate Comparison', fontsize=12, fontweight='bold')
    
    for ax in axes.flat:
        ax.set_xticklabels(algorithms, rotation=15, ha='right')
    
    plt.suptitle('Agent Performance Comparison', fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {save_path}")
    
    plt.show()


def create_report(
    results: Dict[str, Any],
    output_dir: str = 'experiments/reports'
):
    """
    Create a comprehensive visualization report
    
    Args:
        results: Results dictionary from agent evaluation
        output_dir: Directory to save report figures
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\nGenerating visualization report in {output_dir}...")
    
    eval_results = results.get('evaluation', results)
    
    # Outcome distribution
    if 'outcomes' in eval_results:
        plot_outcome_distribution(
            eval_results['outcomes'],
            save_path=os.path.join(output_dir, 'outcomes.png')
        )
    
    print(f"✓ Report generated successfully!")
