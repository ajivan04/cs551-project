"""
Performance metrics and evaluation utilities for value-based care 
reinforcement learning agents.

This module implements quantitative evaluation metrics including
the Value-Based Care (VBC) composite score, cost-effectiveness ratios,
and outcome distribution analysis.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any


def calculate_vbc_score(
    outcomes: Dict[str, int],
    mean_cost: float,
    mean_length: float,
    total_episodes: int
) -> float:
    """
    Calculate composite Value-Based Care (VBC) performance metric.
    
    The VBC score integrates multiple clinical and economic outcomes into 
    a single scalar metric ranging from 0 to 100. Components include:
    
    - Patient outcomes (success rate, mortality, premature discharge)
    - Cost efficiency relative to baseline standards
    - Length of stay optimization
    
    Score interpretation:
        80-100: Excellent performance
        60-80:  Above average
        40-60:  Average
        0-40:   Below standard
    
    Parameters:
        outcomes: Dictionary of outcome type frequencies
        mean_cost: Average cost per episode (in thousands USD)
        mean_length: Average length of stay (days)
        total_episodes: Total number of episodes evaluated
    
    Returns:
        Composite VBC score (0-100 scale)
    """
    # Success rate (0-40 points)
    success_rate = outcomes.get('successful_discharge', 0) / total_episodes
    success_score = success_rate * 40
    
    # Mortality penalty (0 to -30 points)
    mortality_rate = outcomes.get('mortality', 0) / total_episodes
    mortality_penalty = mortality_rate * -30
    
    # Premature discharge penalty
    premature_rate = outcomes.get('premature_discharge', 0) / total_episodes
    premature_penalty = premature_rate * -20
    
    # Cost efficiency (0-25 points)
    # Target: under $20k is excellent, over $30k is poor
    if mean_cost <= 20.0:
        cost_score = 25
    elif mean_cost <= 30.0:
        cost_score = 25 - ((mean_cost - 20.0) / 10.0) * 25
    else:
        cost_score = max(0, 25 - (mean_cost - 20.0))
    
    # Length of stay efficiency (0-25 points)
    # Target: 3-7 days is optimal
    if 3.0 <= mean_length <= 7.0:
        los_score = 25
    elif mean_length < 3.0:
        # Too short - possible premature discharge
        los_score = max(0, 25 - (3.0 - mean_length) * 10)
    else:
        # Too long - inefficient
        los_score = max(0, 25 - (mean_length - 7.0) * 3)
    
    total_score = success_score + mortality_penalty + premature_penalty + cost_score + los_score
    
    # Normalize to 0-100 range
    return max(0, min(100, total_score))


def calculate_cost_effectiveness(
    successful_discharges: int,
    total_cost: float
) -> float:
    """
    Calculate cost per successful discharge
    
    Returns:
        Cost per successful discharge (in thousands)
    """
    if successful_discharges == 0:
        return float('inf')
    
    return total_cost / successful_discharges


def compare_agents(results: List[Dict[str, Any]]) -> pd.DataFrame:
    """
    Compare multiple agent evaluation results
    
    Args:
        results: List of evaluation result dictionaries
        
    Returns:
        DataFrame with comparison metrics
    """
    comparison = []
    
    for result in results:
        metrics = result.get('evaluation', result)
        
        row = {
            'Algorithm': result.get('algorithm', 'Unknown'),
            'Mean Reward': metrics['mean_reward'],
            'Success Rate (%)': metrics['success_rate'] * 100,
            'Mortality Rate (%)': metrics['mortality_rate'] * 100,
            'Mean Cost ($k)': metrics['mean_cost'],
            'Mean Length (days)': metrics['mean_length'],
            'VBC Score': calculate_vbc_score(
                metrics['outcomes'],
                metrics['mean_cost'],
                metrics['mean_length'],
                sum(metrics['outcomes'].values())
            )
        }
        
        comparison.append(row)
    
    df = pd.DataFrame(comparison)
    return df.sort_values('VBC Score', ascending=False)


def analyze_episode(episode_history: List[Dict]) -> Dict[str, Any]:
    """
    Analyze a single episode trajectory
    
    Args:
        episode_history: List of states/actions from an episode
        
    Returns:
        Dictionary with episode analytics
    """
    total_cost = sum(state['cost'] for state in episode_history)
    total_reward = sum(state['reward'] for state in episode_history)
    
    # Action distribution
    action_counts = {}
    for state in episode_history:
        action = state['action']
        action_counts[action] = action_counts.get(action, 0) + 1
    
    # Severity progression
    severity_values = [state['severity'] for state in episode_history]
    severity_change = severity_values[-1] - severity_values[0]
    
    analytics = {
        'length': len(episode_history),
        'total_cost': total_cost,
        'total_reward': total_reward,
        'action_distribution': action_counts,
        'initial_severity': severity_values[0],
        'final_severity': severity_values[-1],
        'severity_change': severity_change,
        'avg_cost_per_day': total_cost / len(episode_history) if episode_history else 0
    }
    
    return analytics


class MetricsTracker:
    """Track and aggregate metrics across multiple episodes"""
    
    def __init__(self):
        self.episodes = []
        self.rewards = []
        self.costs = []
        self.lengths = []
        self.outcomes = {
            'successful_discharge': 0,
            'mortality': 0,
            'premature_discharge': 0,
            'max_length': 0
        }
    
    def add_episode(
        self, 
        reward: float, 
        cost: float, 
        length: int, 
        outcome: str
    ):
        """Add episode metrics"""
        self.rewards.append(reward)
        self.costs.append(cost)
        self.lengths.append(length)
        
        if outcome in self.outcomes:
            self.outcomes[outcome] += 1
    
    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics"""
        total_episodes = len(self.rewards)
        
        if total_episodes == 0:
            return {}
        
        summary = {
            'total_episodes': total_episodes,
            'mean_reward': np.mean(self.rewards),
            'std_reward': np.std(self.rewards),
            'mean_cost': np.mean(self.costs),
            'std_cost': np.std(self.costs),
            'mean_length': np.mean(self.lengths),
            'std_length': np.std(self.lengths),
            'success_rate': self.outcomes['successful_discharge'] / total_episodes,
            'mortality_rate': self.outcomes['mortality'] / total_episodes,
            'outcomes': self.outcomes.copy(),
            'vbc_score': calculate_vbc_score(
                self.outcomes,
                np.mean(self.costs),
                np.mean(self.lengths),
                total_episodes
            ),
            'cost_per_success': calculate_cost_effectiveness(
                self.outcomes['successful_discharge'],
                sum(self.costs)
            )
        }
        
        return summary
    
    def reset(self):
        """Reset all metrics"""
        self.episodes = []
        self.rewards = []
        self.costs = []
        self.lengths = []
        self.outcomes = {
            'successful_discharge': 0,
            'mortality': 0,
            'premature_discharge': 0,
            'max_length': 0
        }


def print_metrics_summary(metrics: Dict[str, Any], title: str = "Experimental Results"):
    """
    Display formatted summary of agent performance metrics.
    
    Parameters:
        metrics: Dictionary containing evaluation metrics
        title: Header text for the summary output
    """
    print(f"\n{'='*60}")
    print(f"{title}")
    print(f"{'='*60}")
    
    if 'total_episodes' in metrics:
        print(f"Episodes: {metrics['total_episodes']}")
    
    if 'mean_reward' in metrics:
        print(f"\nPerformance:")
        print(f"  Mean Reward: {metrics['mean_reward']:.2f} ± {metrics.get('std_reward', 0):.2f}")
        print(f"  VBC Score: {metrics.get('vbc_score', 0):.2f}/100")
    
    if 'mean_cost' in metrics:
        print(f"\nCost Efficiency:")
        print(f"  Mean Cost: ${metrics['mean_cost']:.1f}k ± ${metrics.get('std_cost', 0):.1f}k")
        if 'cost_per_success' in metrics and metrics['cost_per_success'] != float('inf'):
            print(f"  Cost per Success: ${metrics['cost_per_success']:.1f}k")
    
    if 'mean_length' in metrics:
        print(f"\nLength of Stay:")
        print(f"  Mean: {metrics['mean_length']:.1f} ± {metrics.get('std_length', 0):.1f} days")
    
    if 'outcomes' in metrics:
        total = sum(metrics['outcomes'].values())
        print(f"\nOutcomes:")
        for outcome, count in metrics['outcomes'].items():
            pct = (count / total * 100) if total > 0 else 0
            print(f"  {outcome.replace('_', ' ').title()}: {count} ({pct:.1f}%)")
    
    print(f"{'='*60}\n")
