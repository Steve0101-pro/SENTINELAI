from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ============================================================
# PROJECT DIRECTORIES
# ============================================================

DIRECTORIES = [
    # --------------------------------------------------------
    # Application / FastAPI
    # --------------------------------------------------------
    "app",
    "app/api",
    "app/api/routes",
    "app/api/schemas",
    "app/api/middleware",
    "app/core",
    "app/db",
    "app/db/models",
    "app/db/repositories",
    "app/services",
    "app/services/fraud",
    "app/services/risk",
    "app/services/explanations",
    "app/services/feature_engineering",
    "app/workers",

    # --------------------------------------------------------
    # Machine Learning
    # --------------------------------------------------------
    "ml",
    "ml/data",
    "ml/data/raw",
    "ml/data/interim",
    "ml/data/processed",
    "ml/data/external",
    "ml/preprocessing",
    "ml/features",
    "ml/training",
    "ml/evaluation",
    "ml/inference",
    "ml/models",
    "ml/monitoring",
    "ml/explainability",
    "ml/experiments",

    # --------------------------------------------------------
    # Data pipelines and streaming
    # --------------------------------------------------------
    "pipelines",
    "pipelines/batch",
    "pipelines/streaming",
    "pipelines/ingestion",
    "pipelines/transformation",
    "pipelines/validation",
    "pipelines/generation",

    # --------------------------------------------------------
    # Apache Airflow
    # --------------------------------------------------------
    "airflow",
    "airflow/dags",
    "airflow/plugins",
    "airflow/logs",

    # --------------------------------------------------------
    # Feast feature store
    # --------------------------------------------------------
    "feature_store",
    "feature_store/feature_repo",
    "feature_store/feature_repo/data",
    "feature_store/feature_repo/definitions",

    # --------------------------------------------------------
    # Monitoring and observability
    # --------------------------------------------------------
    "monitoring",
    "monitoring/prometheus",
    "monitoring/grafana",
    "monitoring/grafana/dashboards",
    "monitoring/grafana/provisioning",
    "monitoring/evidently",
    "monitoring/alerts",
    "monitoring/logging",

    # --------------------------------------------------------
    # Infrastructure and deployment
    # --------------------------------------------------------
    "infrastructure",
    "infrastructure/docker",
    "infrastructure/kubernetes",
    "infrastructure/kubernetes/base",
    "infrastructure/kubernetes/overlays",
    "infrastructure/terraform",
    "infrastructure/terraform/modules",
    "infrastructure/terraform/environments",
    "infrastructure/azure",

    # --------------------------------------------------------
    # Configuration
    # --------------------------------------------------------
    "configs",
    "configs/model",
    "configs/data",
    "configs/monitoring",
    "configs/logging",

    # --------------------------------------------------------
    # Testing
    # --------------------------------------------------------
    "tests",
    "tests/unit",
    "tests/integration",
    "tests/api",
    "tests/ml",
    "tests/pipelines",
    "tests/fixtures",
    "tests/performance",

    # --------------------------------------------------------
    # Notebooks and research
    # --------------------------------------------------------
    "notebooks",
    "notebooks/exploratory",
    "notebooks/feature_engineering",
    "notebooks/model_experiments",
    "notebooks/evaluation",

    # --------------------------------------------------------
    # Scripts
    # --------------------------------------------------------
    "scripts",
    "scripts/data",
    "scripts/training",
    "scripts/evaluation",
    "scripts/deployment",
    "scripts/maintenance",

    # --------------------------------------------------------
    # CI/CD
    # --------------------------------------------------------
    ".github",
    ".github/workflows",

    # --------------------------------------------------------
    # Documentation
    # --------------------------------------------------------
    "docs",
    "docs/architecture",
    "docs/api",
    "docs/deployment",
    "docs/data",
    "docs/ml",
    "docs/operations",

    # --------------------------------------------------------
    # Logs and artifacts
    # --------------------------------------------------------
    "logs",
    "artifacts",
    "artifacts/models",
    "artifacts/reports",
    "artifacts/plots",
    "artifacts/metrics",
    "artifacts/explanations",

    # --------------------------------------------------------
    # Shared utilities
    # --------------------------------------------------------
    "common",
    "common/utils",
    "common/exceptions",
    "common/constants",
]

# Python directories that should be importable packages.
PYTHON_PACKAGES = [
    "app",
    "app/api",
    "app/api/routes",
    "app/api/schemas",
    "app/api/middleware",
    "app/core",
    "app/db",
    "app/db/models",
    "app/db/repositories",
    "app/services",
    "app/services/fraud",
    "app/services/risk",
    "app/services/explanations",
    "app/services/feature_engineering",
    "app/workers",
    "ml",
    "ml/data",
    "ml/preprocessing",
    "ml/features",
    "ml/training",
    "ml/evaluation",
    "ml/inference",
    "ml/monitoring",
    "ml/explainability",
    "ml/experiments",
    "pipelines",
    "pipelines/batch",
    "pipelines/streaming",
    "pipelines/ingestion",
    "pipelines/transformation",
    "pipelines/validation",
    "pipelines/generation",
    "common",
    "common/utils",
    "common/exceptions",
    "common/constants",
    "scripts",
    "tests",
    "tests/unit",
    "tests/integration",
    "tests/api",
    "tests/ml",
    "tests/pipelines",
    "tests/fixtures",
    "tests/performance",
]


def create_directories() -> None:
    """Create all project directories."""

    created = 0

    for directory in DIRECTORIES:
        path = ROOT / directory

        if not path.exists():
            path.mkdir(parents=True, exist_ok=True)
            created += 1

        # Keep otherwise-empty directories in Git.
        gitkeep = path / ".gitkeep"

        if not any(path.iterdir()):
            gitkeep.touch(exist_ok=True)

    print(f"[OK] Directory structure ready: {created} new directories")


def create_python_packages() -> None:
    """Create missing __init__.py files."""

    created = 0

    for package in PYTHON_PACKAGES:
        package_path = ROOT / package
        package_path.mkdir(parents=True, exist_ok=True)

        init_file = package_path / "__init__.py"

        if not init_file.exists():
            init_file.touch()
            created += 1

    print(f"[OK] Python packages initialized: {created} new __init__.py files")


def display_structure() -> None:
    """Display the generated project structure."""

    print("\nSentinelAI project structure")
    print("=" * 55)

    for directory in DIRECTORIES:
        depth = directory.count("/")
        name = Path(directory).name

        print(f"{'    ' * depth}{name}/")

    
    print(f"Project root: {ROOT}")


def main() -> None:
    print("\nInitializing SentinelAI scaffold...\n")

    try:
        create_directories()
        create_python_packages()
        display_structure()

        print("\n[SUCCESS] SentinelAI scaffold created successfully.")

    except OSError as exc:
        print(f"\n[ERROR] Scaffold creation failed: {exc}")
        raise


if __name__ == "__main__":
    main()
