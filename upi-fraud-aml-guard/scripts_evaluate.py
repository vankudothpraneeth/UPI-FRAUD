"""Reproduce the README evaluation numbers: python scripts_evaluate.py"""
from src.evaluate import comparison_table, failure_analysis, savings_estimate
from src.model import FraudGuard

if __name__ == "__main__":
    guard = FraudGuard().fit()
    test = guard.scores()
    print(f"Rows: {len(guard.featured)}  fraud rate: {guard.featured['is_fraud'].mean():.2%}"
          f"  test-period frauds: {int(test['is_fraud'].sum())}")
    print("\n", comparison_table(test).to_string())
    print("\n", failure_analysis(test).to_string())
    print("\n", savings_estimate(test))
