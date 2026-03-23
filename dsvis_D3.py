#!/usr/bin/env python3
"""
Test script for D3 dataset (Ames Housing).
Dataset: D3/ames_housing.csv
Query focuses on housing price analysis, feature importance, and market trends.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dsstar2 import DSConfig, DSStarLangGraph

def test_d3_ames_housing():
    """Test D3 dataset: Ames housing market analysis."""
    # Load configuration
    import yaml
    with open("config.yaml", "r") as f:
        config_defaults = yaml.safe_load(f) or {}

    # Configure for D3
    config = DSConfig(
        run_id=config_defaults.get("run_id"),
        max_refinement_rounds=5,
        interactive=False,
        mode="visualization",
        model_provider=config_defaults.get("model_provider"),
        preserve_artifacts=True
    )

    query = "Create a price prediction visualization for Ames houses, classifying them into price tiers (affordable/moderate/premium). Generate a final visual that shows the decision model and accurately predicts house prices based on key features."

    print(f"\n{'='*70}")
    print(f"Testing D3 Dataset: Ames Housing")
    print(f"{'='*70}")
    print(f"Dataset: D3/ames_housing.csv")
    print(f"Query: {query}")
    print(f"Run ID: {config.run_id}")

    # Run pipeline
    agent = DSStarLangGraph(config)
    result = agent.run(query, ["D3/ames_housing.csv"])

    print(f"\n{'='*70}")
    print(f"D3 Test Results:")
    print(f"Run ID: {result['run_id']}")
    print(f"Output: {result.get('output_file', 'N/A')}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"{'='*70}\n")

    return result

if __name__ == "__main__":
    test_d3_ames_housing()
