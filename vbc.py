"""
VBC RL Optimizer - Main Orchestration Script

This script orchestrates the complete workflow:
1. Generate simulated patient data
2. Train RL agent
3. Evaluate performance
4. Generate visualizations and reports
"""

import os
import sys
import argparse
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data.patient_generator import PatientDataGenerator, PatientConfig
from data.mimic_loader import MIMICDataLoader
from agents.rl_agent import VBCAgent
from utils.metrics import print_metrics_summary
from utils.visualization import create_report


def setup_directories():
    """Create necessary project directory structure"""
    directories = [
        'data',
        'experiments',
        'experiments/models',
        'experiments/logs',
        'experiments/results',
        'experiments/figures'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("[Setup] Project directories initialized.")


def load_mimic_data(
    essential_features_path: str = 'essential_features.csv',
    outcome_features_path: str = 'outcome_features.csv'
):
    """Load MIMIC-IV patient data"""
    print(f"\n{'='*60}")
    print("STEP 1: Loading MIMIC-IV Patient Data")
    print(f"{'='*60}\n")
    
    loader = MIMICDataLoader(
        essential_features_path=essential_features_path,
        outcome_features_path=outcome_features_path
    )
    
    patient_data = loader.get_processed_data()
    
    print(f"\n[Data] MIMIC-IV data loading complete.")
    
    return patient_data


def generate_patient_data(n_patients: int = 1000, output_path: str = 'data/patient_cohort.csv'):
    """Generate simulated patient data"""
    print(f"\n{'='*60}")
    print("STEP 1: Generating Simulated Patient Data")
    print(f"{'='*60}\n")
    
    config = PatientConfig(n_patients=n_patients)
    generator = PatientDataGenerator(config)
    
    cohort = generator.generate_patient_cohort()
    cohort.to_csv(output_path, index=False)
    
    print(f"\nGenerated {len(cohort)} patients")
    print(f"Average age: {cohort['age'].mean():.1f} ± {cohort['age'].std():.1f}")
    print(f"Average severity: {cohort['severity_score'].mean():.2f} ± {cohort['severity_score'].std():.2f}")
    print(f"\nData saved to: {output_path}")
    
    return cohort


def train_agent(
    algorithm: str,
    patient_data_path: str,
    timesteps: int = 100000
):
    """Train RL agent"""
    print(f"\n{'='*60}")
    print(f"STEP 2: Training {algorithm.upper()} Agent")
    print(f"{'='*60}\n")
    
    import pandas as pd
    patient_data = pd.read_csv(patient_data_path)
    
    agent = VBCAgent(
        algorithm=algorithm,
        patient_data=patient_data
    )
    
    train_metrics = agent.train(
        total_timesteps=timesteps,
        eval_freq=max(5000, timesteps // 20),
        save_freq=max(10000, timesteps // 10)
    )
    
    return agent, train_metrics


def evaluate_agent(agent: VBCAgent, n_episodes: int = 100):
    """Evaluate trained agent"""
    print(f"\n{'='*60}")
    print("STEP 3: Evaluating Agent Performance")
    print(f"{'='*60}\n")
    
    eval_metrics = agent.evaluate(n_episodes=n_episodes, render=False)
    
    return eval_metrics


def generate_report(train_metrics, eval_metrics, algorithm: str):
    """Generate final report"""
    print(f"\n{'='*60}")
    print("STEP 4: Generating Report")
    print(f"{'='*60}\n")
    
    results = {
        'algorithm': algorithm,
        'training': train_metrics,
        'evaluation': eval_metrics
    }
    
    # Print summary
    print_metrics_summary(eval_metrics, f"{algorithm.upper()} Agent Performance")
    
    # Save results
    import json
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = f"experiments/results/metrics_{algorithm}_{timestamp}.json"
    
    with open(results_path, 'w') as f:
        # Convert numpy types to native Python for JSON serialization
        def convert(obj):
            if hasattr(obj, 'item'):
                return obj.item()
            return obj
        
        json_results = {
            'algorithm': results['algorithm'],
            'training': {k: convert(v) for k, v in results['training'].items()},
            'evaluation': {
                k: (convert(v) if k != 'outcomes' else v) 
                for k, v in results['evaluation'].items()
            }
        }
        json.dump(json_results, f, indent=2)
    
    print(f"[Results] Evaluation metrics saved to: {results_path}")
    
    # Generate minimal visualizations for publication
    try:
        create_report(results, output_dir='experiments/figures')
    except Exception as e:
        print(f"[Warning] Figure generation failed: {e}")
    
    return results


def main():
    """Main workflow"""
    parser = argparse.ArgumentParser(
        description='VBC RL Optimizer - Complete Workflow',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test run with synthetic data
  python vbc.py --quick
  
  # Use MIMIC-IV data
  python vbc.py --use-mimic --algorithm ppo --timesteps 200000
  
  # Full training run with PPO on synthetic data
  python vbc.py --algorithm ppo --timesteps 200000
  
  # Train with existing data
  python vbc.py --data-path data/patient_cohort.csv --skip-data
  
  # Compare algorithms with MIMIC data
  python vbc.py --use-mimic --algorithm dqn --timesteps 100000
  python vbc.py --use-mimic --algorithm ppo --timesteps 100000
        """
    )
    
    parser.add_argument(
        '--algorithm', 
        type=str, 
        default='ppo',
        choices=['ppo', 'dqn', 'a2c'],
        help='RL algorithm to use (default: ppo)'
    )
    
    parser.add_argument(
        '--timesteps',
        type=int,
        default=500000, 
        help='Training timesteps (default: 500000)'
    )
    
    parser.add_argument(
        '--n-patients',
        type=int,
        default=1000,
        help='Number of patients to generate (default: 1000)'
    )
    
    parser.add_argument(
        '--eval-episodes',
        type=int,
        default=100,
        help='Number of evaluation episodes (default: 100)'
    )
    
    parser.add_argument(
        '--data-path',
        type=str,
        default='data/patient_cohort.csv',
        help='Path to patient data CSV'
    )
    
    parser.add_argument(
        '--use-mimic',
        action='store_true',
        help='Use MIMIC-IV data instead of synthetic data'
    )
    
    parser.add_argument(
        '--mimic-essential',
        type=str,
        default='essential_features.csv',
        help='Path to MIMIC essential features CSV (default: essential_features.csv)'
    )
    
    parser.add_argument(
        '--mimic-outcome',
        type=str,
        default='outcome_features.csv',
        help='Path to MIMIC outcome features CSV (default: outcome_features.csv)'
    )
    
    parser.add_argument(
        '--skip-data',
        action='store_true',
        help='Skip data generation/loading (use existing data from --data-path)'
    )
    
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Quick test run (500 patients, 10k timesteps, 20 eval episodes)'
    )
    
    args = parser.parse_args()
    
    # Quick mode overrides
    if args.quick:
        args.n_patients = 500
        args.timesteps = 10000
        args.eval_episodes = 20
        print("\n[Configuration] Quick evaluation mode enabled (reduced dataset and training time).\n")
    
    print(f"""
{'='*60}
VBC RL Optimizer - Value-Based Care Optimization using RL
{'='*60}

Configuration:
  Algorithm: {args.algorithm.upper()}
  Training Timesteps: {args.timesteps:,}
  Data Source: {'MIMIC-IV' if args.use_mimic else 'Synthetic'}
  Patients: {args.n_patients:,}
  Evaluation Episodes: {args.eval_episodes}
  Data Path: {args.data_path}

{'='*60}
    """)
    
    # Setup
    setup_directories()
    
    # Step 1: Generate or load data
    if not args.skip_data:
        if args.use_mimic:
            # Load MIMIC data
            patient_data = load_mimic_data(
                essential_features_path=args.mimic_essential,
                outcome_features_path=args.mimic_outcome
            )
            # Save to data path for compatibility
            patient_data.to_csv(args.data_path, index=False)
            print(f"[Data] Processed dataset saved to: {args.data_path}")
        else:
            # Generate synthetic data
            patient_data = generate_patient_data(
                n_patients=args.n_patients,
                output_path=args.data_path
            )
    else:
        print(f"\n[Data] Loading existing dataset from {args.data_path}")
    
    # Step 2: Train agent
    agent, train_metrics = train_agent(
        algorithm=args.algorithm,
        patient_data_path=args.data_path,
        timesteps=args.timesteps
    )
    
    # Step 3: Evaluate agent
    eval_metrics = evaluate_agent(agent, n_episodes=args.eval_episodes)
    
    # Step 4: Generate report
    results = generate_report(train_metrics, eval_metrics, args.algorithm)
    
    # Final summary
    print(f"\n{'='*60}")
    print("EXPERIMENTAL WORKFLOW COMPLETE")
    print(f"{'='*60}\n")
    
    print("Output Locations:")
    print(f"  Training logs: experiments/logs/")
    print(f"  Evaluation results: experiments/results/")
    print(f"  Publication figures: experiments/figures/")
    print(f"  Trained model: experiments/models/{train_metrics['run_name']}_final.zip")
    print(f"\nPerformance Metrics:")
    print(f"  VBC Score: {eval_metrics.get('vbc_score', 0):.2f}/100")
    print(f"  Success Rate: {eval_metrics['success_rate']*100:.1f}%")
    print(f"  Mean Cost: ${eval_metrics['mean_cost']:.1f}k\n")


if __name__ == "__main__":
    main()
