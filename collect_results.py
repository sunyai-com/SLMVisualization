#!/usr/bin/env python3
"""
Results collector for Section 4.3.1 experiment data.
Reads experiments_log.json and generates summary statistics.
"""

import json
import csv
from pathlib import Path
from collections import defaultdict

def check_visualization_exists(run_id):
    """Check if visualization PNG exists in final_output directory."""
    if not run_id or run_id == "unknown":
        return False

    final_output_dir = Path("runs") / run_id / "final_output"
    if final_output_dir.exists():
        pngs = list(final_output_dir.glob("*.png"))
        return len(pngs) > 0
    return False

def collect_results():
    """Analyze experiments_log.json and generate summary statistics."""

    log_path = Path("experiments_log.json")
    if not log_path.exists():
        print(f"ERROR: {log_path} not found. Run run_experiments.py first.")
        return

    with open(log_path, "r") as f:
        log = json.load(f)

    print(f"\n{'='*70}")
    print(f"Analyzing {len(log)} experiment runs...")
    print(f"{'='*70}\n")

    # Group results by dataset
    by_dataset = defaultdict(list)
    for entry in log:
        dataset_id = entry["dataset"]
        by_dataset[dataset_id].append(entry)

    # Calculate per-dataset statistics
    results = []
    for dataset_id in sorted(by_dataset.keys()):
        entries = by_dataset[dataset_id]
        dataset_name = entries[0]["name"]

        # Check verification (visualization exists)
        passes = sum(1 for e in entries if check_visualization_exists(e.get("run_id")))
        pass_rate = (passes / len(entries) * 100) if entries else 0

        # Iterations stats
        iterations = [e.get("iterations", 0) for e in entries if "error" not in e]
        avg_iterations = sum(iterations) / len(iterations) if iterations else 0
        max_iterations = max(iterations) if iterations else 0
        min_iterations = min(iterations) if iterations else 0

        # Timing stats (exclude errors)
        times = [e.get("elapsed_s", 0) for e in entries if "error" not in e]
        avg_time = sum(times) / len(times) if times else 0
        max_time = max(times) if times else 0
        min_time = min(times) if times else 0

        # Error count
        errors = sum(1 for e in entries if "error" in e)

        results.append({
            "Dataset": dataset_id,
            "Name": dataset_name,
            "Runs": len(entries),
            "Passed": passes,
            "Pass Rate (%)": f"{pass_rate:.1f}",
            "Avg Iterations": f"{avg_iterations:.1f}",
            "Min Iterations": int(min_iterations),
            "Max Iterations": int(max_iterations),
            "Avg Time (s)": f"{avg_time:.1f}",
            "Min Time (s)": f"{min_time:.1f}",
            "Max Time (s)": f"{max_time:.1f}",
            "Errors": errors,
        })

    # Print summary table
    print("SUMMARY STATISTICS BY DATASET:")
    print("-" * 130)
    headers = ["Dataset", "Name", "Runs", "Passed", "Pass%", "Avg Iter", "Min-Max Iter", "Avg Time", "Min-Max Time", "Errors"]
    print(f"{'Dataset':<8} {'Name':<20} {'Runs':<6} {'Passed':<8} {'Pass%':<8} {'Avg Iter':<10} {'Min-Max':<12} {'Avg Time':<10} {'Min-Max':<15} {'Errors':<6}")
    print("-" * 130)

    for r in results:
        min_max_iter = f"{r['Min Iterations']}-{r['Max Iterations']}"
        min_max_time = f"{r['Min Time (s)']}-{r['Max Time (s)']}"
        print(
            f"{r['Dataset']:<8} {r['Name']:<20} {r['Runs']:<6} {r['Passed']:<8} {r['Pass Rate (%)']:<8} "
            f"{r['Avg Iterations']:<10} {min_max_iter:<12} {r['Avg Time (s)']:<10} {min_max_time:<15} {r['Errors']:<6}"
        )

    print("-" * 130)

    # Write detailed CSV
    csv_path = Path("results_table.csv")
    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "Dataset", "Name", "Runs", "Passed", "Pass Rate (%)",
            "Avg Iterations", "Min Iterations", "Max Iterations",
            "Avg Time (s)", "Min Time (s)", "Max Time (s)", "Errors"
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(r)

    print(f"\nDetailed results saved to: {csv_path.absolute()}\n")

    # Overall statistics
    total_runs = len(log)
    successful_runs = sum(1 for e in log if "error" not in e)
    total_passes = sum(1 for e in log if check_visualization_exists(e.get("run_id")))
    overall_pass_rate = (total_passes / total_runs * 100) if total_runs else 0
    overall_avg_time = sum(e.get("elapsed_s", 0) for e in log if "error" not in e) / successful_runs if successful_runs else 0

    print(f"OVERALL STATISTICS:")
    print(f"  Total runs: {total_runs}")
    print(f"  Successful: {successful_runs}")
    print(f"  Passed (visualization exists): {total_passes}")
    print(f"  Overall pass rate: {overall_pass_rate:.1f}%")
    print(f"  Average time per run: {overall_avg_time:.1f}s")
    print()

if __name__ == "__main__":
    collect_results()
