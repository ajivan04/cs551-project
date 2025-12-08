"""
Markov Decision Process environment for value-based care optimization.

This module implements a custom Gymnasium environment that simulates
clinical decision-making in an emergency department setting. The agent
must balance patient outcomes (mortality minimization, successful discharge)
with resource utilization (cost reduction, length of stay optimization).

The environment utilizes real-world patient data from MIMIC-IV to generate
clinically realistic state transitions and outcome probabilities.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Dict, Tuple, Any, Optional
import pandas as pd


class VBCEnvironment(gym.Env):
    """
    Value-Based Care Markov Decision Process Environment.
    
    Simulates clinical decision-making for emergency department patients
    where an RL agent must optimize treatment decisions to maximize
    patient outcomes while minimizing healthcare costs.
    
    State Space (23-dimensional):
        - Demographics: age, gender, comorbidity indicators
        - Vital signs: 6 physiological measurements  
        - Laboratory values: 6 clinical test results
        - Temporal features: days hospitalized, cumulative cost
        - Severity: composite patient acuity score
        
    Action Space (6 discrete actions):
        0: Discharge patient (end episode)
        1: Continue monitoring (minimal intervention)
        2: Perform diagnostic testing
        3: Conservative medical treatment
        4: Aggressive medical treatment  
        5: Intensive care unit (ICU) admission
        
    Reward Function:
        - Successful discharge: +200 reward
        - Mortality event: -200 penalty
        - Cost penalty: proportional to expenses incurred
        - Per-timestep penalty: encourages efficient care
        - Bonuses: cost-efficient discharge, appropriate ICU utilization
    """
    
    metadata = {'render_modes': ['human']}
    
    # Cost parameters (in thousands of dollars per day)
    COSTS = {
        'monitoring': 1.0,
        'diagnostics': 2.5,
        'conservative_treatment': 3.0,
        'aggressive_treatment': 5.0,
        'icu': 8.0,
        'discharge': 0.5,
    }
    
    # Outcome rewards
    REWARDS = {
        'successful_discharge': 100.0,
        'mortality': -200.0,
        'adverse_event': -50.0,
        'daily_penalty': -0.5,
        'cost_efficient_discharge': 50.0,  # Bonus for low-cost success
    }
    
    def __init__(
        self, 
        patient_data: Optional[pd.DataFrame] = None,
        max_episode_length: int = 100, 
        cost_weight: float = 0.5  # Increased from 0.1 to prioritize cost reduction
    ):
        super().__init__()
        
        self.patient_data = patient_data
        self.max_episode_length = max_episode_length
        self.cost_weight = cost_weight  # Weight for cost penalty in reward
        
        # Define action space
        self.action_space = spaces.Discrete(6)
        
        # Define observation space
        # [age, gender(0/1), 6 comorbidity indicators, 6 vitals, 6 labs, days, cost, severity]
        # Comorbidity indicators: has_comorbidities, multiple_comorbidities, elderly, high_acuity, diabetes, hypertension
        self.observation_space = spaces.Box(
            low=np.array([
                0,    # age
                0,    # gender
                *[0]*6,   # comorbidities (binary)
                40, 60, 40, 8, 35.0, 80,  # vitals (HR, SBP, DBP, RR, Temp, SpO2)
                0, 0, 0, 0, 120, 2.5,     # labs (WBC, Hgb, Plt, Creat, Na, K)
                0,    # days in hospital
                0,    # cumulative cost
                0     # severity score
            ], dtype=np.float32),
            high=np.array([
                100,  # age
                1,    # gender
                *[1]*6,   # comorbidities
                200, 220, 140, 40, 42.0, 100,  # vitals
                50, 25, 800, 15, 160, 8,       # labs
                self.max_episode_length,        # days
                500,  # cumulative cost (in thousands)
                10    # severity score
            ], dtype=np.float32),
            dtype=np.float32
        )
        
        # Episode state
        self.current_patient = None
        self.current_state = None
        self.day = 0
        self.cumulative_cost = 0
        self.episode_history = []
        
    def reset(
        self, 
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset environment and start new episode with a new patient"""
        super().reset(seed=seed)
        
        # Generate or select a patient
        if self.patient_data is not None and len(self.patient_data) > 0:
            # Select random patient from dataset
            self.current_patient = self.patient_data.iloc[
                self.np_random.integers(len(self.patient_data))
            ].to_dict()
        else:
            # Generate random patient if no data provided
            self.current_patient = self._generate_random_patient()
        
        # Initialize episode
        self.day = 0
        self.cumulative_cost = 0
        self.episode_history = []
        
        # Set initial state
        self.current_state = self._get_observation()
        
        return self.current_state, {}
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one timestep
        
        Returns:
            observation, reward, terminated, truncated, info
        """
        self.day += 1
        
        # Convert action to int (in case it's a numpy array)
        action = int(action)
        
        # Map action to intervention
        action_name, action_cost = self._get_action_details(action)
        self.cumulative_cost += action_cost
        
        # Update patient state based on action
        treatment_effect = self._apply_treatment(action)
        
        # Adjust ICU incentive - only for truly critical patients (severity > 8)
        if action == 5 and self.current_patient['severity_score'] > 8:
            reward_bonus = 20.0  # Encourage ICU only for critical patients
        else:
            reward_bonus = 0.0
        
        # Penalize ICU overuse for non-critical patients
        if action == 5 and self.current_patient['severity_score'] < 7:
            reward_bonus = -10.0  # Discourage unnecessary ICU admission
        
        # Natural disease progression
        self._update_patient_status()
        
        # Check outcomes
        terminated = False
        truncated = False
        reward = self.REWARDS['daily_penalty'] + reward_bonus
        info = {'action_taken': action_name}
        
        # Action 0: Discharge
        if action == 0:
            if self.current_patient['severity_score'] < 3.0:
                # Successful discharge
                reward += self.REWARDS['successful_discharge']
                reward -= self.cost_weight * self.cumulative_cost
                
                # Bonus for cost-efficient discharge (< $15k)
                if self.cumulative_cost < 15.0:
                    reward += self.REWARDS['cost_efficient_discharge']
                    info['cost_efficient'] = True
                
                terminated = True
                info['outcome'] = 'successful_discharge'
            else:
                # Premature discharge - adverse event
                reward += self.REWARDS['adverse_event']
                terminated = True
                info['outcome'] = 'premature_discharge'
        
        # Check for mortality
        mortality_risk = self._calculate_mortality_risk()
        if self.np_random.random() < mortality_risk:
            reward += self.REWARDS['mortality']
            terminated = True
            info['outcome'] = 'mortality'
        
        # Check for maximum episode length
        if self.day >= self.max_episode_length:
            truncated = True
            info['outcome'] = 'max_length'
        
        # Cost penalty
        reward -= self.cost_weight * action_cost
        
        # Update state
        self.current_state = self._get_observation()
        
        # Track history
        self.episode_history.append({
            'day': self.day,
            'action': action_name,
            'cost': action_cost,
            'severity': self.current_patient['severity_score'],
            'reward': reward
        })
        
        info['cumulative_cost'] = self.cumulative_cost
        info['severity'] = self.current_patient['severity_score']
        
        return self.current_state, reward, terminated, truncated, info
    
    def _get_action_details(self, action: int) -> Tuple[str, float]:
        """Map action index to name and cost"""
        action_map = {
            0: ('discharge', self.COSTS['discharge']),
            1: ('monitoring', self.COSTS['monitoring']),
            2: ('diagnostics', self.COSTS['diagnostics']),
            3: ('conservative_treatment', self.COSTS['conservative_treatment']),
            4: ('aggressive_treatment', self.COSTS['aggressive_treatment']),
            5: ('icu_admission', self.COSTS['icu']),
        }
        return action_map[action]
    
    def _apply_treatment(self, action: int) -> float:
        """Apply treatment effect to patient severity"""
        action = int(action)  # Ensure action is an integer
        severity = self.current_patient['severity_score']
        
        if action == 1:  # Monitoring - more effective for low severity
            effect = -0.2 if severity < 5 else -0.05
        elif action == 2:  # Diagnostics - helps guide treatment
            effect = -0.3  # Better understanding leads to better care
        elif action == 3:  # Conservative treatment - good for moderate severity
            effect = -0.7 if severity < 7 else -0.3
        elif action == 4:  # Aggressive treatment - for higher severity
            effect = -1.2 if severity > 5 else -0.4
        elif action == 5:  # ICU - Most effective for critical patients only
            effect = -2.5 if severity > 8 else -1.0  # Adjusted thresholds
        else:  # Discharge
            effect = 0.0
        
        # Add some randomness
        effect += self.np_random.normal(0, 0.1)
        
        self.current_patient['severity_score'] = max(
            0, 
            self.current_patient['severity_score'] + effect
        )
        
        return effect
    
    def _update_patient_status(self):
        """Natural disease progression"""
        severity = self.current_patient['severity_score']
        
        # Comorbidities slow recovery - handle both MIMIC and synthetic data
        comorbidity_count = 0
        
        # Check for MIMIC-style indicators
        if 'has_comorbidities' in self.current_patient:
            comorbidity_count = self.current_patient.get('multiple_comorbidities', 0) * 3
            if self.current_patient.get('has_comorbidities', 0):
                comorbidity_count = max(comorbidity_count, 1)
        else:
            # Fall back to synthetic data style
            comorbidity_count = sum([
                self.current_patient.get(f'comorbidity_{c}', 0) 
                for c in ['diabetes', 'hypertension', 'heart_failure', 'copd', 'ckd', 'cancer']
            ])
        
        # Natural progression (slightly worsens without treatment)
        natural_change = 0.1 * (severity / 10) * (1 + comorbidity_count * 0.1)
        natural_change += self.np_random.normal(0, 0.15)
        
        self.current_patient['severity_score'] = np.clip(
            severity + natural_change,
            0, 10
        )
    
    def _calculate_mortality_risk(self) -> float:
        """Calculate probability of mortality"""
        severity = self.current_patient['severity_score']
        age = self.current_patient.get('anchor_age', self.current_patient.get('age', 65))
        
        # Handle both MIMIC and synthetic comorbidity data
        comorbidity_count = 0
        if 'has_comorbidities' in self.current_patient:
            comorbidity_count = self.current_patient.get('multiple_comorbidities', 0) * 3
            if self.current_patient.get('has_comorbidities', 0):
                comorbidity_count = max(comorbidity_count, 1)
        else:
            comorbidity_count = sum([
                self.current_patient.get(f'comorbidity_{c}', 0)
                for c in ['diabetes', 'hypertension', 'heart_failure', 'copd', 'ckd', 'cancer']
            ])
        
        # Base risk increases with severity, age, and comorbidities
        # Reduced parameters to achieve 8-12% mortality rate (closer to baseline 8%)
        base_risk = 0.0001  # Reduced from 0.001 (10x reduction)
        severity_risk = (severity / 10) ** 3 * 0.02  # Reduced from 0.1 (5x reduction)
        age_risk = ((age - 18) / 82) * 0.005  # Reduced from 0.02 (4x reduction)
        comorbidity_risk = comorbidity_count * 0.002  # Reduced from 0.01 (5x reduction)
        
        total_risk = base_risk + severity_risk + age_risk + comorbidity_risk
        
        return min(total_risk, 0.15)  # Cap at 15% per day (reduced from 50%)
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector from current patient state"""
        p = self.current_patient
        
        # Handle both synthetic and MIMIC data structures
        age = p.get('anchor_age', p.get('age', 65))
        gender = p.get('gender_binary', 1 if p.get('gender') == 'M' else 0)
        
        # Comorbidities - use MIMIC indicators or fall back to synthetic
        has_comorbidities = p.get('has_comorbidities', 0)
        multiple_comorbidities = p.get('multiple_comorbidities', 0)
        elderly = p.get('elderly', 0)
        high_acuity = p.get('high_acuity', 0)
        
        # Additional comorbidity flags for compatibility
        comorbidity_diabetes = p.get('comorbidity_diabetes', 0)
        comorbidity_hypertension = p.get('comorbidity_hypertension', 0)
        
        # Vitals - MIMIC uses different names
        heart_rate = p.get('heartrate', p.get('heart_rate', 80))
        systolic_bp = p.get('sbp', p.get('systolic_bp', 120))
        diastolic_bp = p.get('dbp', p.get('diastolic_bp', 80))
        respiratory_rate = p.get('resprate', p.get('respiratory_rate', 16))
        temperature = p.get('temperature', 37.0)
        oxygen_sat = p.get('o2sat', p.get('oxygen_saturation', 98))
        
        # Labs (MIMIC data doesn't have labs, use defaults or synthetic)
        wbc = p.get('wbc', 7.5)
        hemoglobin = p.get('hemoglobin', 14)
        platelets = p.get('platelets', 250)
        creatinine = p.get('creatinine', 1.0)
        sodium = p.get('sodium', 140)
        potassium = p.get('potassium', 4.0)
        
        obs = [
            age / 100,  # Normalize
            gender,
            # Comorbidities - use MIMIC indicators first
            has_comorbidities,
            multiple_comorbidities,
            elderly,
            high_acuity,
            comorbidity_diabetes,
            comorbidity_hypertension,
            # Vitals
            heart_rate / 200,
            systolic_bp / 220,
            diastolic_bp / 140,
            respiratory_rate / 40,
            temperature / 42,
            oxygen_sat / 100,
            # Labs
            wbc / 50,
            hemoglobin / 25,
            platelets / 800,
            creatinine / 15,
            sodium / 160,
            potassium / 8,
            # Episode info
            self.day / self.max_episode_length,
            self.cumulative_cost / 500,
            p['severity_score'] / 10
        ]
        
        return np.array(obs, dtype=np.float32)
    
    def _generate_random_patient(self) -> Dict:
        """Generate a random patient for testing"""
        age = self.np_random.integers(18, 100)
        severity = self.np_random.beta(2, 5) * 10
        
        patient = {
            'age': age,
            'gender': self.np_random.choice(['M', 'F']),
            'severity_score': severity,
            'comorbidity_diabetes': int(self.np_random.random() < 0.3),
            'comorbidity_hypertension': int(self.np_random.random() < 0.4),
            'comorbidity_heart_failure': int(self.np_random.random() < 0.2),
            'comorbidity_copd': int(self.np_random.random() < 0.2),
            'comorbidity_ckd': int(self.np_random.random() < 0.15),
            'comorbidity_cancer': int(self.np_random.random() < 0.1),
            'heart_rate': 80 + severity * 2,
            'systolic_bp': 120 + self.np_random.normal(0, 15),
            'diastolic_bp': 80 + self.np_random.normal(0, 10),
            'respiratory_rate': 16 + severity * 0.5,
            'temperature': 37.0 + self.np_random.normal(0, 0.5),
            'oxygen_saturation': 98 - severity * 0.5,
            'wbc': 7.5 + self.np_random.normal(0, 2),
            'hemoglobin': 14 + self.np_random.normal(0, 2),
            'platelets': 250 + self.np_random.normal(0, 50),
            'creatinine': 1.0 + self.np_random.normal(0, 0.3),
            'sodium': 140 + self.np_random.normal(0, 3),
            'potassium': 4.0 + self.np_random.normal(0, 0.3),
        }
        
        return patient
    
    def render(self, mode='human'):
        """Render the environment state"""
        if mode == 'human':
            p = self.current_patient
            print(f"\n{'='*50}")
            print(f"Day {self.day} | Cost: ${self.cumulative_cost:.1f}k")
            print(f"Severity: {p['severity_score']:.2f}/10")
            print(f"Age: {p['age']:.0f} | Gender: {p.get('gender', 'U')}")
            print(f"Vitals: HR={p.get('heart_rate', 0):.0f} BP={p.get('systolic_bp', 0):.0f}/{p.get('diastolic_bp', 0):.0f} SpO2={p.get('oxygen_saturation', 0):.1f}%")
            print(f"{'='*50}\n")


def test_environment():
    """Test the VBC environment"""
    print("Testing VBC Environment...")
    
    env = VBCEnvironment()
    
    # Test reset
    obs, info = env.reset(seed=42)
    print(f"Observation shape: {obs.shape}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    
    # Run a few random steps
    print("\nRunning random episode:")
    env.render()
    
    for i in range(10):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        
        print(f"Step {i+1}: Action={action}, Reward={reward:.2f}, "
              f"Severity={info['severity']:.2f}, Cost=${info['cumulative_cost']:.1f}k")
        
        if terminated or truncated:
            print(f"Episode ended: {info.get('outcome', 'unknown')}")
            break
    
    print("\n[Test] Environment validation complete.")


if __name__ == "__main__":
    test_environment()
