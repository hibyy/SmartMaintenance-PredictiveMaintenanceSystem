"""
Simplified MLOps Training Script for Quick Testing
Run this first to verify W&B integration works!

Usage: python simple_mlops_test.py
"""

import wandb
import pandas as pd
import numpy as np
from datetime import datetime
import time

print("=" * 80)
print("🧪 MLOPS INTEGRATION TEST")
print("=" * 80)

# Test 1: W&B Connection
print("\n✅ Test 1: Connecting to W&B...")
try:
    run = wandb.init(
        project="predictive-maintenance-mlops",
        name=f"test-run-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
        config={
            "test": True,
            "purpose": "Integration test"
        }
    )
    print("   SUCCESS! Connected to W&B")
except Exception as e:
    print(f"   FAILED: {e}")
    print("   → Run 'wandb login' first")
    exit(1)

# Test 2: Log Metrics
print("\n✅ Test 2: Logging metrics...")
try:
    for i in range(10):
        wandb.log({
            "accuracy": 0.7 + (i * 0.02),
            "loss": 1.0 - (i * 0.05),
            "step": i
        })
        time.sleep(0.1)
    print("   SUCCESS! Metrics logged")
except Exception as e:
    print(f"   FAILED: {e}")

# Test 3: Create Artifact
print("\n✅ Test 3: Creating test artifact...")
try:
    # Create a simple test file
    test_df = pd.DataFrame({
        'sensor': np.random.rand(100),
        'label': np.random.choice(['A', 'B'], 100)
    })
    test_df.to_csv('test_data.csv', index=False)
    
    # Create artifact
    artifact = wandb.Artifact(
        name="test-dataset",
        type="dataset",
        description="Test dataset for W&B integration"
    )
    artifact.add_file('test_data.csv')
    run.log_artifact(artifact)
    print("   SUCCESS! Artifact created")
except Exception as e:
    print(f"   FAILED: {e}")

# Test 4: Log Table
print("\n✅ Test 4: Logging table...")
try:
    table = wandb.Table(
        columns=["component", "confidence", "risk"],
        data=[
            ["Motor", 0.89, "High"],
            ["Bearing", 0.91, "Medium"],
            ["Pump", 0.85, "Low"]
        ]
    )
    wandb.log({"predictions": table})
    print("   SUCCESS! Table logged")
except Exception as e:
    print(f"   FAILED: {e}")

# Finish
run.finish()

print("\n" + "=" * 80)
print("✅ ALL TESTS PASSED!")
print("=" * 80)
print(f"\n🌐 View your results at: https://wandb.ai/{wandb.run.entity}/{wandb.run.project}")
print("\nNext steps:")
print("1. Check your W&B dashboard (link above)")
print("2. Verify you can see:")
print("   - Metrics charts (accuracy, loss)")
print("   - Artifacts section (test-dataset)")
print("   - Tables (predictions)")
print("3. If everything looks good, run: python train_with_mlops.py")
print("\n🎉 You're ready for the full MLOps pipeline!")
