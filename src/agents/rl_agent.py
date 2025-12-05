"""
Reinforcement Learning Agent Training for VBC Optimization

This module implements training logic for RL agents using Stable-Baselines3,
supporting DQN, PPO, and A2C algorithms.
"""

import os
from typing import Optional, Dict, Any
import numpy as np
import pandas as pd
from datetime import datetime

from stable_baselines3 import PPO, DQN, A2C
from stable_baselines3.common.callbacks import (
    BaseCallback, 
    EvalCallback, 
    CheckpointCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from environment.vbc_env import VBCEnvironment


class VBCTrainingCallback(BaseCallback):
    """
    Custom callback for tracking VBC-specific metrics during training
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_costs = []
        self.episode_outcomes = []
        
    def _on_step(self) -> bool:
        # Access info from the environment
        if len(self.locals.get('infos', [])) > 0:
            info = self.locals['infos'][0]
            
            # Track when episode ends
            if self.locals.get('dones', [False])[0]:
                # Log metrics
                if 'episode' in self.locals:
                    episode_reward = self.locals['episode']['r']
                    self.episode_rewards.append(episode_reward)
                
                if 'cumulative_cost' in info:
                    self.episode_costs.append(info['cumulative_cost'])
                
                if 'outcome' in info:
                    self.episode_outcomes.append(info['outcome'])
        
        return True
    
    def get_metrics(self) -> Dict[str, Any]:
        """Return training metrics"""
        return {
            'mean_reward': np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0,
            'mean_cost': np.mean(self.episode_costs[-100:]) if self.episode_costs else 0,
            'total_episodes': len(self.episode_rewards)
        }


class VBCAgent:
    """
    Wrapper class for training RL agents on the VBC environment
    """
    
    SUPPORTED_ALGORITHMS = {
        'ppo': PPO,
        'dqn': DQN,
        'a2c': A2C
    }
    
    def __init__(
        self,
        algorithm: str = 'ppo',
        patient_data: Optional[pd.DataFrame] = None,
        model_save_dir: str = 'experiments/models',
        log_dir: str = 'experiments/logs'
    ):
        """
        Initialize VBC agent
        
        Args:
            algorithm: Algorithm to use ('ppo', 'dqn', 'a2c')
            patient_data: DataFrame with patient data for training
            model_save_dir: Directory to save trained models
            log_dir: Directory for tensorboard logs
        """
        if algorithm.lower() not in self.SUPPORTED_ALGORITHMS:
            raise ValueError(
                f"Algorithm must be one of {list(self.SUPPORTED_ALGORITHMS.keys())}"
            )
        
        self.algorithm_name = algorithm.lower()
        self.algorithm_class = self.SUPPORTED_ALGORITHMS[self.algorithm_name]
        self.patient_data = patient_data
        self.model_save_dir = model_save_dir
        self.log_dir = log_dir
        
        # Create directories
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        
        self.model = None
        self.env = None
        
    def create_environment(self, max_episode_length: int = 30) -> VBCEnvironment:
        """Create and return a VBC environment"""
        env = VBCEnvironment(
            patient_data=self.patient_data,
            max_episode_length=max_episode_length
        )
        env = Monitor(env)
        return env
    
    def train(
        self,
        total_timesteps: int = 100000,
        eval_freq: int = 5000,
        save_freq: int = 10000,
        algorithm_params: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Train the RL agent
        
        Args:
            total_timesteps: Total training timesteps
            eval_freq: Frequency of evaluation
            save_freq: Frequency of model checkpoints
            algorithm_params: Additional parameters for the algorithm
            
        Returns:
            Dictionary with training metrics
        """
        print(f"\n{'='*60}")
        print(f"Training {self.algorithm_name.upper()} Agent for VBC Optimization")
        print(f"{'='*60}\n")
        
        # Create environment
        self.env = self.create_environment()
        
        # Default parameters per algorithm
        default_params = self._get_default_params()
        if algorithm_params:
            default_params.update(algorithm_params)
        
        # Create timestamp for this run
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{self.algorithm_name}_{timestamp}"
        
        # Initialize model
        print(f"Initializing {self.algorithm_name.upper()} model...")
        self.model = self.algorithm_class(
            "MlpPolicy",
            self.env,
            verbose=1,
            tensorboard_log=os.path.join(self.log_dir, run_name),
            **default_params
        )
        
        # Setup callbacks
        callbacks = []
        
        # Custom VBC callback
        vbc_callback = VBCTrainingCallback()
        callbacks.append(vbc_callback)
        
        # Checkpoint callback
        checkpoint_callback = CheckpointCallback(
            save_freq=save_freq,
            save_path=os.path.join(self.model_save_dir, run_name),
            name_prefix=self.algorithm_name
        )
        callbacks.append(checkpoint_callback)
        
        # Evaluation callback
        eval_env = self.create_environment()
        eval_callback = EvalCallback(
            eval_env,
            best_model_save_path=os.path.join(self.model_save_dir, run_name, 'best'),
            log_path=os.path.join(self.log_dir, run_name, 'eval'),
            eval_freq=eval_freq,
            deterministic=True,
            render=False
        )
        callbacks.append(eval_callback)
        
        # Train
        print(f"\nStarting training for {total_timesteps:,} timesteps...")
        print(f"Tensorboard logs: {os.path.join(self.log_dir, run_name)}")
        print(f"Model checkpoints: {os.path.join(self.model_save_dir, run_name)}\n")
        
        self.model.learn(
            total_timesteps=total_timesteps,
            callback=callbacks,
            progress_bar=True
        )
        
        # Save final model
        final_model_path = os.path.join(self.model_save_dir, f"{run_name}_final")
        self.model.save(final_model_path)
        print(f"\n✓ Training complete! Final model saved to: {final_model_path}")
        
        # Get metrics
        metrics = vbc_callback.get_metrics()
        metrics['run_name'] = run_name
        metrics['total_timesteps'] = total_timesteps
        metrics['model_path'] = final_model_path
        
        return metrics
    
    def _get_default_params(self) -> Dict[str, Any]:
        """Get default hyperparameters for each algorithm"""
        if self.algorithm_name == 'ppo':
            return {
                'learning_rate': 3e-4,
                'n_steps': 2048,
                'batch_size': 64,
                'n_epochs': 10,
                'gamma': 0.99,
                'gae_lambda': 0.95,
                'clip_range': 0.2,
                'ent_coef': 0.01,
            }
        elif self.algorithm_name == 'dqn':
            return {
                'learning_rate': 1e-4,
                'buffer_size': 100000,
                'learning_starts': 1000,
                'batch_size': 32,
                'gamma': 0.99,
                'target_update_interval': 1000,
                'exploration_fraction': 0.1,
                'exploration_final_eps': 0.05,
            }
        elif self.algorithm_name == 'a2c':
            return {
                'learning_rate': 7e-4,
                'n_steps': 5,
                'gamma': 0.99,
                'gae_lambda': 1.0,
                'ent_coef': 0.01,
            }
        else:
            return {}
    
    def load_model(self, model_path: str):
        """Load a trained model"""
        print(f"Loading model from {model_path}...")
        self.model = self.algorithm_class.load(model_path)
        print("✓ Model loaded successfully!")
    
    def evaluate(
        self, 
        n_episodes: int = 100,
        render: bool = False
    ) -> Dict[str, Any]:
        """
        Evaluate the trained agent
        
        Args:
            n_episodes: Number of episodes to evaluate
            render: Whether to render episodes
            
        Returns:
            Dictionary with evaluation metrics
        """
        if self.model is None:
            raise ValueError("No model loaded. Train or load a model first.")
        
        print(f"\nEvaluating agent over {n_episodes} episodes...")
        
        eval_env = self.create_environment()
        
        episode_rewards = []
        episode_costs = []
        episode_lengths = []
        outcomes = {
            'successful_discharge': 0,
            'mortality': 0,
            'premature_discharge': 0,
            'max_length': 0
        }
        
        for episode in range(n_episodes):
            obs, _ = eval_env.reset()
            done = False
            episode_reward = 0
            steps = 0
            
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env.step(action)
                episode_reward += reward
                steps += 1
                done = terminated or truncated
                
                if render and episode < 5:  # Render first 5 episodes
                    eval_env.render()
            
            episode_rewards.append(episode_reward)
            episode_costs.append(info.get('cumulative_cost', 0))
            episode_lengths.append(steps)
            
            outcome = info.get('outcome', 'unknown')
            if outcome in outcomes:
                outcomes[outcome] += 1
        
        # Calculate metrics
        metrics = {
            'mean_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'mean_cost': np.mean(episode_costs),
            'std_cost': np.std(episode_costs),
            'mean_length': np.mean(episode_lengths),
            'success_rate': outcomes['successful_discharge'] / n_episodes,
            'mortality_rate': outcomes['mortality'] / n_episodes,
            'outcomes': outcomes
        }
        
        # Print results
        print(f"\n{'='*60}")
        print(f"Evaluation Results ({n_episodes} episodes)")
        print(f"{'='*60}")
        print(f"Mean Reward: {metrics['mean_reward']:.2f} ± {metrics['std_reward']:.2f}")
        print(f"Mean Cost: ${metrics['mean_cost']:.1f}k ± ${metrics['std_cost']:.1f}k")
        print(f"Mean Episode Length: {metrics['mean_length']:.1f} days")
        print(f"\nOutcomes:")
        print(f"  Successful Discharge: {outcomes['successful_discharge']} ({metrics['success_rate']*100:.1f}%)")
        print(f"  Mortality: {outcomes['mortality']} ({metrics['mortality_rate']*100:.1f}%)")
        print(f"  Premature Discharge: {outcomes['premature_discharge']}")
        print(f"  Max Length: {outcomes['max_length']}")
        print(f"{'='*60}\n")
        
        return metrics


def main():
    """Train and evaluate a VBC agent"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train VBC RL Agent')
    parser.add_argument('--algorithm', type=str, default='ppo', 
                       choices=['ppo', 'dqn', 'a2c'],
                       help='RL algorithm to use')
    parser.add_argument('--timesteps', type=int, default=100000,
                       help='Total training timesteps')
    parser.add_argument('--eval-episodes', type=int, default=50,
                       help='Number of episodes for evaluation')
    parser.add_argument('--data-path', type=str, default=None,
                       help='Path to patient data CSV')
    
    args = parser.parse_args()
    
    # Load patient data if provided
    patient_data = None
    if args.data_path and os.path.exists(args.data_path):
        print(f"Loading patient data from {args.data_path}...")
        patient_data = pd.read_csv(args.data_path)
        print(f"Loaded {len(patient_data)} patients")
    
    # Create agent
    agent = VBCAgent(
        algorithm=args.algorithm,
        patient_data=patient_data
    )
    
    # Train
    train_metrics = agent.train(total_timesteps=args.timesteps)
    
    print(f"\nTraining Summary:")
    print(f"  Mean Reward (last 100 episodes): {train_metrics['mean_reward']:.2f}")
    print(f"  Mean Cost (last 100 episodes): ${train_metrics['mean_cost']:.1f}k")
    print(f"  Total Episodes: {train_metrics['total_episodes']}")
    
    # Evaluate
    eval_metrics = agent.evaluate(n_episodes=args.eval_episodes)
    
    # Save results
    results = {
        'training': train_metrics,
        'evaluation': eval_metrics
    }
    
    results_path = os.path.join(
        'experiments', 
        f"results_{train_metrics['run_name']}.txt"
    )
    with open(results_path, 'w') as f:
        f.write("VBC RL Agent Training Results\n")
        f.write("="*60 + "\n\n")
        f.write(f"Algorithm: {args.algorithm.upper()}\n")
        f.write(f"Training Timesteps: {args.timesteps:,}\n")
        f.write(f"\nTraining Metrics:\n")
        for key, value in train_metrics.items():
            f.write(f"  {key}: {value}\n")
        f.write(f"\nEvaluation Metrics ({args.eval_episodes} episodes):\n")
        for key, value in eval_metrics.items():
            if key != 'outcomes':
                f.write(f"  {key}: {value}\n")
    
    print(f"\n✓ Results saved to {results_path}")
    print(f"\nTo view training progress in Tensorboard:")
    print(f"  tensorboard --logdir experiments/logs")


if __name__ == "__main__":
    main()
