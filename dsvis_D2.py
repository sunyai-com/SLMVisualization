#!/usr/bin/env python3
"""
Test script for D2 dataset (NYC Taxi Data).
Dataset: D2/nyc_taxi_2023_01_sample.csv
Query focuses on taxi trip patterns, fare analysis, and spatio-temporal trends.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dsstar2 import DSConfig, DSStarLangGraph

def test_d2_nyc_taxi():
    """Test D2 dataset: NYC taxi trip analysis."""
    # Load configuration
    import yaml
    with open("config.yaml", "r") as f:
        config_defaults = yaml.safe_load(f) or {}

    # Configure for D2
    config = DSConfig(
        run_id=config_defaults.get("run_id"),
        max_refinement_rounds=5,
        interactive=False,
        mode="visualization",
        model_provider=config_defaults.get("model_provider"),
        preserve_artifacts=True
    )

    query = "Create a visualization that predicts taxi demand across NYC neighborhoods at different times of day. Generate a final visual showing demand classification (low/medium/high) with clear patterns for optimal pickup locations and timing."
    print(f"\n{'='*70}")
    print(f"Testing D2 Dataset: NYC Taxi Data")
    print(f"{'='*70}")
    print(f"Dataset: D2/nyc_taxi_2023_01_sample.csv")
    print(f"Query: {query}")
    print(f"Run ID: {config.run_id}")

    # Run pipeline
    agent = DSStarLangGraph(config)
    result = agent.run(query, ["D2/nyc_taxi_2023_01_sample.csv"])

    print(f"\n{'='*70}")
    print(f"D2 Test Results:")
    print(f"Run ID: {result['run_id']}")
    print(f"Output: {result.get('output_file', 'N/A')}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"{'='*70}\n")

    return result

if __name__ == "__main__":
    test_d2_nyc_taxi()
