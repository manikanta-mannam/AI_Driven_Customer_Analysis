"""CLI entry point to launch the dashboard or API."""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="AI-Driven Customer Analysis Platform")
    parser.add_argument(
        "command",
        choices=["dashboard", "api", "generate-data", "import-kaggle", "generate-ab-test"],
        help="dashboard | api | generate-data | import-kaggle | generate-ab-test",
    )
    parser.add_argument("--port", type=int, default=None, help="Port override")
    parser.add_argument("--source", type=str, default=None, help="Path to raw Kaggle CSV")
    args = parser.parse_args()

    if args.command == "dashboard":
        port = args.port or 8501
        subprocess.run(
            [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "dashboard.py"), "--server.port", str(port)],
            cwd=ROOT,
        )
    elif args.command == "api":
        import uvicorn

        uvicorn.run("api.main:app", host="0.0.0.0", port=args.port or 8000, reload=True)
    elif args.command == "generate-data":
        from src.data_generator import ensure_sample_data

        df = ensure_sample_data()
        print(f"Generated {len(df):,} transactions for {df['customer_id'].nunique():,} customers.")
    elif args.command == "import-kaggle":
        from src.config import KAGGLE_RAW_PATH
        from src.dataset_loader import import_kaggle_online_retail

        source = args.source or KAGGLE_RAW_PATH
        df = import_kaggle_online_retail(source)
        print(f"Imported {len(df):,} transactions for {df['customer_id'].nunique():,} customers.")
    elif args.command == "generate-ab-test":
        from src.ab_testing import ensure_ab_test_data

        df = ensure_ab_test_data()
        print(f"Generated A/B test data with {len(df):,} users.")


if __name__ == "__main__":
    main()
