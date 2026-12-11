"""Generate the synthetic fixture and run an explicitly synthetic job."""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main():
    from medical_ai_lab.core import LABEL, SmokeConfig, SYNTHETIC, default_config, initialize_paths
    from medical_ai_lab.data import generate, save_dataset
    from medical_ai_lab.experiments import reserve
    from medical_ai_lab.smoke import execute

    parser = argparse.ArgumentParser(description=LABEL)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-id")
    modes.add_argument("--synthetic", action="store_true")
    modes.add_argument("--cuda-check", action="store_true")
    modes.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    initialize_paths()
    config = default_config()
    if args.generate_only:
        save_dataset(generate(config), SYNTHETIC)
        return
    if args.cuda_check:
        config = SmokeConfig.model_validate(config.model_dump() | {
            "models": ["xgboost"], "device": "cuda",
        })
    run_id = args.run_id or reserve(config)
    print(f"{LABEL} · run_id={run_id}", flush=True)
    result = execute(run_id)
    print(f"status=passed elapsed_seconds={result['elapsed_seconds']:.3f}")


if __name__ == "__main__":
    main()
