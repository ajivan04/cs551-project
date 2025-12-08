"""
Recalculate VBC Score for existing results
"""
import json
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from utils.metrics import calculate_vbc_score

# Load the results file
with open('experiments/reports/results_ppo_20251206_145613.json', 'r') as f:
    results = json.load(f)

eval_data = results['evaluation']

# Calculate VBC score
vbc_score = calculate_vbc_score(
    eval_data['outcomes'],
    eval_data['mean_cost'],
    eval_data['mean_length'],
    sum(eval_data['outcomes'].values())
)

print(f"\n{'='*60}")
print("VBC Score Calculation Breakdown")
print(f"{'='*60}")
print(f"\nInputs:")
print(f"  Success Rate: {eval_data['outcomes']['successful_discharge']}/100 = {eval_data['outcomes']['successful_discharge']/100:.1%}")
print(f"  Mortality Rate: {eval_data['outcomes']['mortality']}/100 = {eval_data['outcomes']['mortality']/100:.1%}")
print(f"  Premature Discharge: {eval_data['outcomes']['premature_discharge']}/100 = {eval_data['outcomes']['premature_discharge']/100:.1%}")
print(f"  Mean Cost: ${eval_data['mean_cost']:.1f}k")
print(f"  Mean Length: {eval_data['mean_length']:.1f} days")

# Calculate components
success_rate = eval_data['outcomes']['successful_discharge'] / 100
success_score = success_rate * 40

mortality_rate = eval_data['outcomes']['mortality'] / 100
mortality_penalty = mortality_rate * -30

premature_rate = eval_data['outcomes']['premature_discharge'] / 100
premature_penalty = premature_rate * -20

mean_cost = eval_data['mean_cost']
if mean_cost <= 20.0:
    cost_score = 25
elif mean_cost <= 30.0:
    cost_score = 25 - ((mean_cost - 20.0) / 10.0) * 25
else:
    cost_score = max(0, 25 - (mean_cost - 20.0))

mean_length = eval_data['mean_length']
if 3.0 <= mean_length <= 7.0:
    los_score = 25
elif mean_length < 3.0:
    los_score = max(0, 25 - (3.0 - mean_length) * 10)
else:
    los_score = max(0, 25 - (mean_length - 7.0) * 3)

print(f"\nScore Components:")
print(f"  Success Score (0-40):        {success_score:>6.2f}")
print(f"  Mortality Penalty (0 to -30): {mortality_penalty:>6.2f}")
print(f"  Premature Penalty (0 to -20): {premature_penalty:>6.2f}")
print(f"  Cost Score (0-25):           {cost_score:>6.2f}")
print(f"  LOS Score (0-25):            {los_score:>6.2f}")
print(f"  {'-'*40}")
print(f"  TOTAL VBC SCORE (0-100):     {vbc_score:>6.2f}")

print(f"\n{'='*60}")
print(f"VBC Score: {vbc_score:.2f}/100")
if vbc_score >= 80:
    rating = "✅ Excellent"
elif vbc_score >= 60:
    rating = "✅ Good"
elif vbc_score >= 40:
    rating = "⚠️ Fair"
else:
    rating = "❌ Needs Improvement"
print(f"Rating: {rating}")
print(f"{'='*60}\n")

# Update the results file
eval_data['vbc_score'] = vbc_score
with open('experiments/reports/results_ppo_20251206_145613.json', 'w') as f:
    json.dump(results, f, indent=2)

print("✅ Updated results file with VBC score")
