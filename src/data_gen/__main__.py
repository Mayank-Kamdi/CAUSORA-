"""CLI entrypoint for `python -m src.data_gen`."""

from src.data_gen.synthetic_generator import generate_synthetic_dataset, verify_dataset_integrity
from src.ingestion import configure_logging


def main() -> None:
    """Generate and verify the deterministic synthetic dataset."""
    configure_logging()
    manifest = generate_synthetic_dataset()
    summary = verify_dataset_integrity()
    print(
        f"Generated {manifest.total_incidents} incidents (seed={manifest.seed}, "
        f"shuffled={len(manifest.shuffled_incident_ids)}, all_valid={summary.all_valid})"
    )
    if not summary.all_valid:
        raise SystemExit(f"Dataset verification failed: {summary.errors}")


if __name__ == "__main__":
    main()
