#!/usr/bin/env python3
"""
Test script for D1 dataset (Wine Quality).
Dataset: D1/wine.csv
Query focuses on analyzing wine quality characteristics and their relationships.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dsstar2 import DSConfig, DSStarLangGraph

def test_d1_wine_quality():
    """Test D1 dataset: Wine quality analysis."""
    # Load configuration
    import yaml
    with open("config.yaml", "r") as f:
        config_defaults = yaml.safe_load(f) or {}

    # Configure for D1
    config = DSConfig(
        run_id=config_defaults.get("run_id"),
        max_refinement_rounds=5,
        interactive=False,
        mode="visualization",
        model_provider=config_defaults.get("model_provider"),
        preserve_artifacts=True
    )

    query = "Create a optimal classification visualization that predicts wine quality (low/medium/high) based on chemical properties. Use a final visual representation that clearly shows the decision boundaries and classification accuracy."

    print(f"\n{'='*70}")
    print(f"Testing D1 Dataset: Wine Quality")
    print(f"{'='*70}")
    print(f"Dataset: D1/wine.csv")
    print(f"Query: {query}")
    print(f"Run ID: {config.run_id}")

    # Run pipeline
    agent = DSStarLangGraph(config)
    result = agent.run(query, ["D1/wine.csv"])

    print(f"\n{'='*70}")
    print(f"D1 Test Results:")
    print(f"Run ID: {result['run_id']}")
    print(f"Output: {result.get('output_file', 'N/A')}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"{'='*70}\n")

    return result

if __name__ == "__main__":
    test_d1_wine_quality()
