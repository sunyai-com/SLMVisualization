#!/usr/bin/env python3
"""
Test script for D4 dataset (Iris Flowers).
Dataset: D4/iris.csv
Query focuses on flower species classification, feature separation, and botanical patterns.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dsstar2 import DSConfig, DSStarLangGraph

def test_d4_iris():
    """Test D4 dataset: Iris flower species analysis."""
    # Load configuration
    import yaml
    with open("config.yaml", "r") as f:
        config_defaults = yaml.safe_load(f) or {}

    # Configure for D4
    config = DSConfig(
        run_id=config_defaults.get("run_id"),
        max_refinement_rounds=5,
        interactive=False,
        mode="visualization",
        model_provider=config_defaults.get("model_provider"),
        preserve_artifacts=True
    )

    query = "Create a species classification visualization for iris flowers. Generate a final visual that accurately classifies the three iris species (Setosa, Versicolor, Virginica) with clear decision boundaries showing the classification model."

    print(f"\n{'='*70}")
    print(f"Testing D4 Dataset: Iris Flowers")
    print(f"{'='*70}")
    print(f"Dataset: D4/iris.csv")
    print(f"Query: {query}")
    print(f"Run ID: {config.run_id}")

    # Run pipeline
    agent = DSStarLangGraph(config)
    result = agent.run(query, ["D4/iris.csv"])

    print(f"\n{'='*70}")
    print(f"D4 Test Results:")
    print(f"Run ID: {result['run_id']}")
    print(f"Output: {result.get('output_file', 'N/A')}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"{'='*70}\n")

    return result

if __name__ == "__main__":
    test_d4_iris()
