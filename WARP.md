# WARP.md

This file provides guidance to WARP (warp.dev) when working with code in this repository.

Project overview
- Domain: Marine fouling detection/classification from images (per README).
- Language: Python
- Layout: src/ package with minimal utilities implemented; configuration files under config/; notebooks for exploration.
- Note: README references training/inference scripts in scripts/ that do not currently exist in the repo. Treat those as planned entry points unless added.

Environment setup
- Create and activate a virtual environment, then install dependencies from requirements.txt.
  - PowerShell (Windows):
    - python -m venv .venv
    - .venv\Scripts\Activate.ps1
    - pip install -r requirements.txt
  - Bash (Linux/macOS):
    - python -m venv .venv
    - source .venv/bin/activate
    - pip install -r requirements.txt

Common commands
- Lint (static checks):
  - flake8 .
- Format (apply):
  - black .
  - isort .
- Format (check only, CI-style):
  - black --check .
  - isort --check-only .
- Run tests:
  - pytest -q
- Run a single test (by node id or pattern):
  - pytest -q tests/test_module.py::TestClass::test_case
  - pytest -q -k "keyword"
- Launch notebooks:
  - jupyter lab

High-level architecture and where logic lives
- Configuration
  - Files: config/training_config.yaml, config/inference_config.yaml
  - Purpose: Centralize dataset paths, model hyperparameters, augmentation, logging, and hardware settings for training and inference.
  - Notable sections (training): data, model, training, loss, augmentation, validation, logging, hardware, paths.
  - Notable sections (inference): model, input, output (incl. visualization), species, density, performance, api.
- Python package
  - Root: src/marine_fouling/
  - Subpackages present: data/, models/, training/, inference/, utils/
    - Currently implemented modules are in utils/ only. Other subpackages are scaffolds/placeholders with __init__.py.
  - Utilities implemented
    - src/marine_fouling/utils/config.py
      - Provides a Config class that loads YAML or falls back to an internal default dict. Supports dotted get/set and saving back to YAML.
      - Default keys provided include data, model, training, and paths, enabling the rest of the system to read consistent settings even without external YAML.
    - src/marine_fouling/utils/logger.py
      - Provides get_logger and setup_experiment_logger helpers that configure console and optional file logging with a consistent format and timestamped filenames.
- Notebooks
  - notebooks/01_data_exploration.ipynb for exploratory work. Treat notebooks as ad hoc; persistent logic should live under src/.

Reality vs README
- README describes CLI entry points in scripts/ (train_model.py, predict.py, batch_predict.py) and a broader top-level directory layout (data/, models/, tests/, docs/, scripts/), but these files/directories are not currently present in the repository.
- Until those entry points are added, training/inference should be implemented through new modules under src/ and/or new scripts in scripts/ that import from src/marine_fouling.
- If/when those scripts are created, expected usage (based on README):
  - python scripts/train_model.py --config config/training_config.yaml
  - python scripts/predict.py --image path/to/image.jpg --model models/trained/best_model.pth
  - python scripts/batch_predict.py --input_dir data/raw --output_dir results/

Using existing utilities
- Load configuration (from YAML or defaults):
  ```python path=null start=null
  from marine_fouling.utils.config import Config

  cfg = Config("config/training_config.yaml")
  batch_size = cfg.get("data.batch_size", 32)
  models_dir = cfg.get("paths.models_dir", "models")
  ```
- Save modified configuration:
  ```python path=null start=null
  cfg.set("training.learning_rate", 5e-4)
  cfg.save("config/training_config.yaml")
  ```
- Initialize logging for an experiment and write logs to logs/:
  ```python path=null start=null
  from marine_fouling.utils.logger import setup_experiment_logger

  logger = setup_experiment_logger("baseline_cnn", log_dir="logs")
  logger.info("Starting training...")
  ```

Recommendations for future structure (when adding code)
- Implement core pipelines under src/marine_fouling/ aligned to the config schema:
  - data/: dataset classes, transforms/augmentations aligned to training_config.yaml. Prefer torch DataLoader workers using data.num_workers and pin_memory.
  - models/: model factories that read model.architecture, pretrained, num_classes.
  - training/: train/eval loops, schedulers, early stopping using training.* and validation.* configs; persist to paths.checkpoints_dir and paths.trained_models_dir.
  - inference/: image preprocessing and batch prediction adhering to inference_config.yaml, saving outputs/visualizations to output.output_dir.
- Add thin CLI wrappers in scripts/ that parse --config and call into src modules, so the README commands work.

Notes for Warp agents
- Favor PowerShell-compatible command examples when suggesting Windows commands; Python CLI invocations are shell-agnostic.
- Do not assume presence of data/, models/, tests/ unless created; .gitignore excludes these by default. Create them as needed.
- If repository indexing is enabled, prioritize src/ and config/ for understanding behavior; notebooks are exploratory.

