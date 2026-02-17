PYTHON=python

.PHONY: preprocess preprocess_expanded preprocess_merged download_expanded validate_expanded train train_merged test benchmark health bootstrap run api evaluate

preprocess:
	$(PYTHON) scripts/preprocess.py

download_expanded:
	$(PYTHON) scripts/download_expanded_dataset.py

validate_expanded:
	$(PYTHON) scripts/validate_expanded_dataset.py

preprocess_expanded:
	$(PYTHON) scripts/preprocess.py --use-expanded

preprocess_merged:
	$(PYTHON) scripts/preprocess.py --use-expanded --merge-default --output-file data/processed/movies_processed_merged.csv

train:
	$(PYTHON) scripts/train.py

train_merged:
	$(PYTHON) scripts/train.py --input-file data/processed/movies_processed_merged.csv --output-model artifacts/recommender_merged.pkl

test:
	$(PYTHON) -m pytest -q -p no:cacheprovider

benchmark:
	$(PYTHON) scripts/benchmark.py

health:
	$(PYTHON) scripts/health_check.py

bootstrap:
	$(PYTHON) scripts/bootstrap_artifacts.py

run:
	streamlit run app.py

api:
	uvicorn api:app --host 0.0.0.0 --port 8000

evaluate:
	$(PYTHON) scripts/evaluate.py
