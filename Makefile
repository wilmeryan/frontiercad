VERSION := 0.1.0
SANDBOX_IMAGE := frontiercad-sandbox:$(VERSION)
GRADER_IMAGE := frontiercad-grader:$(VERSION)

.PHONY: help install check lint typecheck release-check test test-modal images verify-images

help:
	@echo "make install        install the locked development environment"
	@echo "make check          ruff and the release check"
	@echo "make typecheck      pyright, advisory (not part of check)"
	@echo "make test           run the test suite"
	@echo "make test-modal     also run the tests that create Modal sandboxes"
	@echo "make images         build the sandbox and grader images"
	@echo "make verify-images  run the self-test inside both images"

install:
	uv sync --frozen
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run pyright

release-check:
	uv run frontiercad release-check $(VERSION)

check: lint release-check

test:
	uv run pytest

test-modal:
	FRONTIERCAD_MODAL_TESTS=1 uv run pytest tests/test_modal.py

images:
	docker build --platform linux/amd64 -f docker/sandbox.Dockerfile -t $(SANDBOX_IMAGE) .
	docker build --platform linux/amd64 -f docker/grader.Dockerfile -t $(GRADER_IMAGE) .

verify-images:
	docker run --rm --network none $(SANDBOX_IMAGE) /opt/venv/bin/python /opt/frontiercad/verify_image.py sandbox
	docker run --rm --network none $(GRADER_IMAGE) /opt/venv/bin/python /opt/frontiercad/verify_image.py grader
