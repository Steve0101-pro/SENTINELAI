import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from synthetic.generator import SyntheticGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate reproducible SentinelAI transactions")
    parser.add_argument("--config", default="synthetic/config.yaml")
    parser.add_argument("--output", default="ml/data/raw/synthetic_transactions.csv")
    parser.add_argument("--transactions", type=int, help="Override configured transaction count")
    args = parser.parse_args()

    generator = SyntheticGenerator.from_yaml(args.config)
    if args.transactions is not None:
        generator.transaction_count = args.transactions
    frame = pd.DataFrame([transaction.model_dump(mode="json") for transaction in generator.generate()])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Generated {len(frame)} transactions to {output}")


if __name__ == "__main__":
    main()
