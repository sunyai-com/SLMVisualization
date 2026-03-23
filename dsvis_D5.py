#!/usr/bin/env python3
"""
Test script for D5 dataset (Synthetic Multimodal Data).
Dataset: D5/synthetic_multimodal.csv
Query focuses on pattern discovery, cluster identification, and multimodal data visualization.
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from dsstar2 import DSConfig, DSStarLangGraph

def test_d5_synthetic_multimodal():
    """Test D5 dataset: Synthetic multimodal data analysis."""
    # Load configuration
    import yaml
    with open("config.yaml", "r") as f:
        config_defaults = yaml.safe_load(f) or {}

    # Configure for D5
    config = DSConfig(
        run_id=config_defaults.get("run_id"),
        max_refinement_rounds=5,
        interactive=False,
        mode="visualization",
        model_provider=config_defaults.get("model_provider"),
        preserve_artifacts=True
    )

    query = "Create a clustering visualization for the synthetic multimodal dataset that identifies and classifies distinct data groups. Generate a final visual representation that clearly shows cluster assignments and the decision model for group membership."

    print(f"\n{'='*70}")
    print(f"Testing D5 Dataset: Synthetic Multimodal Data")
    print(f"{'='*70}")
    print(f"Dataset: D5/synthetic_multimodal.csv")
    print(f"Query: {query}")
    print(f"Run ID: {config.run_id}")

    # Run pipeline
    agent = DSStarLangGraph(config)
    result = agent.run(query, ["D5/synthetic_multimodal.csv"])

    print(f"\n{'='*70}")
    print(f"D5 Test Results:")
    print(f"Run ID: {result['run_id']}")
    print(f"Output: {result.get('output_file', 'N/A')}")
    print(f"Total Steps: {result.get('total_steps', 0)}")
    print(f"Iterations: {result.get('iterations', 0)}")
    print(f"{'='*70}\n")

    return result

if __name__ == "__main__":
    test_d5_synthetic_multimodal()
