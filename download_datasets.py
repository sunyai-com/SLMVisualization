#!/usr/bin/env python3
"""
Download and prepare D1–D5 datasets for data visualization experiments.

This script populates the data/D1–D5 folders with datasets used in the research paper.
All datasets are standard and require no authentication.
"""

import sys
import io
from pathlib import Path
import numpy as np
import pandas as pd

# Data directory
DATA_DIR = Path(__file__).parent / "data"


def download_d1_wine():
    """D1: Wine Recognition (UCI, via sklearn)"""
    print("Downloading D1 (Wine Recognition)...")
    try:
        from sklearn.datasets import load_wine

        wine = load_wine()
        df = pd.DataFrame(wine.data, columns=wine.feature_names)
        df.insert(0, 'class', wine.target)

        d1_dir = DATA_DIR / "D1"
        d1_dir.mkdir(parents=True, exist_ok=True)

        # Save dataset
        csv_path = d1_dir / "wine.csv"
        df.to_csv(csv_path, index=False)

        # Save README
        readme_path = d1_dir / "README.txt"
        with open(readme_path, 'w') as f:
            f.write(wine.DESCR)

        print(f"  ✓ {csv_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")
        print(f"  ✓ {readme_path.name}")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        raise


def download_d2_nyc_taxi():
    """D2: NYC Taxi Trip Data (TLC, Jan 2023, sampled 50k rows)"""
    print("Downloading D2 (NYC Taxi Trip Data)...")
    try:
        import requests

        url = 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2023-01.parquet'

        print(f"  Fetching parquet from TLC CDN...")
        response = requests.get(url, timeout=60)
        response.raise_for_status()

        df = pd.read_parquet(io.BytesIO(response.content)).head(50000)

        d2_dir = DATA_DIR / "D2"
        d2_dir.mkdir(parents=True, exist_ok=True)

        # Save as CSV
        csv_path = d2_dir / "nyc_taxi_2023_01_sample.csv"
        df.to_csv(csv_path, index=False)
        print(f"  ✓ {csv_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")

        # Save as parquet
        parquet_path = d2_dir / "nyc_taxi_2023_01_sample.parquet"
        df.to_parquet(parquet_path, index=False)
        print(f"  ✓ {parquet_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        raise


def download_d3_ames_housing():
    """D3: Ames Housing Prices (OpenML)"""
    print("Downloading D3 (Ames Housing Prices)...")
    try:
        from sklearn.datasets import fetch_openml

        print(f"  Fetching from OpenML (may cache locally)...")
        housing = fetch_openml(name='house_prices', version=1, as_frame=True)
        df = housing.frame

        d3_dir = DATA_DIR / "D3"
        d3_dir.mkdir(parents=True, exist_ok=True)

        csv_path = d3_dir / "ames_housing.csv"
        df.to_csv(csv_path, index=False)

        print(f"  ✓ {csv_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        raise


def download_d4_iris():
    """D4: Iris Classification (UCI, via sklearn)"""
    print("Downloading D4 (Iris Classification)...")
    try:
        from sklearn.datasets import load_iris

        iris = load_iris()
        df = pd.DataFrame(iris.data, columns=iris.feature_names)
        df['species'] = [iris.target_names[t] for t in iris.target]

        d4_dir = DATA_DIR / "D4"
        d4_dir.mkdir(parents=True, exist_ok=True)

        csv_path = d4_dir / "iris.csv"
        df.to_csv(csv_path, index=False)

        print(f"  ✓ {csv_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        raise


def download_d5_synthetic_multimodal():
    """D5: Synthetic Multi-Modal Dataset"""
    print("Downloading D5 (Synthetic Multi-Modal)...")
    try:
        rng = np.random.default_rng(42)
        N = 2000

        # Generate synthetic data with multiple modalities
        df = pd.DataFrame({
            # Numeric
            'age': rng.integers(18, 80, N),
            'income': rng.normal(75000, 25000, N),
            'score': rng.uniform(0, 100, N),
            'temperature': rng.normal(20, 10, N),
            'distance': rng.exponential(5, N),

            # Categorical
            'region': rng.choice(['North', 'South', 'East', 'West', 'Central'], N),
            'category': rng.choice(['A', 'B', 'C', 'D'], N),
            'status': rng.choice(['Active', 'Inactive', 'Pending'], N),

            # Temporal
            'date': pd.date_range('2022-01-01', periods=N, freq='D'),
            'hour': rng.integers(0, 24, N),

            # Geographic
            'latitude': rng.uniform(-90, 90, N),
            'longitude': rng.uniform(-180, 180, N),

            # Boolean
            'is_active': rng.choice([True, False], N),
        })

        d5_dir = DATA_DIR / "D5"
        d5_dir.mkdir(parents=True, exist_ok=True)

        csv_path = d5_dir / "synthetic_multimodal.csv"
        df.to_csv(csv_path, index=False)

        print(f"  ✓ {csv_path.name}: {df.shape[0]} rows × {df.shape[1]} cols")

    except Exception as e:
        print(f"  ✗ Error: {e}")
        raise


def main():
    """Download all datasets"""
    print("=" * 70)
    print("Data Visualization Dataset Download")
    print("=" * 70)
    print()

    try:
        download_d1_wine()
        print()
        download_d2_nyc_taxi()
        print()
        download_d3_ames_housing()
        print()
        download_d4_iris()
        print()
        download_d5_synthetic_multimodal()

        print()
        print("=" * 70)
        print("✓ All datasets downloaded successfully!")
        print("=" * 70)

    except Exception as e:
        print()
        print("=" * 70)
        print(f"✗ Download failed: {e}")
        print("=" * 70)
        sys.exit(1)


if __name__ == '__main__':
    main()
