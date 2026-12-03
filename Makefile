VERSION := 0.1.0
SANDBOX_IMAGE := frontiercad-sandbox:$(VERSION)
GRADER_IMAGE := frontiercad-grader:$(VERSION)

.PHONY: help install check lint typecheck typecheck-all release-check test test-modal images verify-images \
	run score hard-list hard-test hard-demo hard-grade hard-run hard-score doctor

# Secrets and settings from .env, if there is one (see .env.example). Never committed.
ifneq (,$(wildcard .env))
include .env
export $(shell sed -n 's/^\([A-Z_][A-Z0-9_]*\)=..*/\1/p' .env)
endif

# Variables for `make run`, `make score` and `make hard-grade`; override on the command line.
SOURCE ?= samples
HARNESS ?= claude-code
MODEL ?= sonnet
EFFORT ?=
N ?= 1
# Where sandboxes run: local Docker if its daemon answers, Modal if not.
BACKEND ?= $(shell docker info >/dev/null 2>&1 && echo docker || echo modal)
WALL_CLOCK_S ?= 10800
OUT ?= runs/$(notdir $(SOURCE))__$(HARNESS)__$(MODEL)
TASK ?= actuator-motor-swap-made-plain
FILE ?= hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.step
ORDER ?=
SANDBOX ?= modal
# Where the hard tasks' checks run: local, or modal (the grader image on Modal).
CHECKS ?= local

help:
	@echo "make install        install the locked development environment"
	@echo "make check          ruff, ty and the release check"
	@echo "make typecheck      ty on the package, the grading command and the image scripts"
	@echo "make typecheck-all  ty on the tests and the hard checks too (advisory)"
	@echo "make test           run the test suite"
	@echo "make test-modal     also run the tests that create Modal sandboxes"
	@echo "make images         build the sandbox and grader images"
	@echo "make verify-images  run the self-test inside both images"
	@echo "make doctor         what is set up: uv, Docker, Modal, tokens"
	@echo "make run            run a model on a task source   SOURCE= HARNESS= MODEL= EFFORT= N= BACKEND=docker|modal"
	@echo "make score          grade what a run handed in      SOURCE= OUT= BACKEND="
	@echo "make hard-list      the five hard tasks and their demo files"
	@echo "make hard-test      unit tests of the hard tasks' checks"
	@echo "make hard-demo      grade one part the model handed in (fails the mould check)"
	@echo "make hard-grade     grade a delivery   TASK= FILE= [ORDER=K-2206] [SANDBOX=modal|docker|none] [CHECKS=local|modal]"
	@echo "make hard-run       run a model on one hard task   TASK= MODEL= EFFORT= N= BACKEND="
	@echo "make hard-score     grade what hard-run handed in  TASK= MODEL= (or OUT=<run dir>)"

install:
	uv sync --frozen
	uv run pre-commit install

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run ty check

# Advisory: reports on the test suites and the hard tasks' checks as well, and never fails the build.
typecheck-all:
	-uv run ty check -c 'src.include=["src","tests","hard","docker"]' --exclude hard/tasks --exclude hard/demo

release-check:
	uv run frontiercad release-check $(VERSION)

check: lint typecheck release-check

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

run:
	uv run frontiercad run --source $(SOURCE) --harness $(HARNESS) --model $(MODEL) $(if $(EFFORT),--effort $(EFFORT)) \
		--n $(N) --backend $(BACKEND) --wall-clock-s $(WALL_CLOCK_S) --out $(OUT)

score:
	uv run frontiercad score --source $(SOURCE) --deliverables $(OUT)/deliverables --out $(OUT)/results.json --backend $(BACKEND)

hard-list:
	uv run python hard/grade.py list

hard-test:
	uv run pytest hard/verifiers/tests

# The demo part fails one check, and grade.py exits 1 for a failing delivery: that is the expected outcome here.
hard-demo:
	-uv run python hard/grade.py grade actuator-motor-swap-made-plain hard/demo/actuator-motor-swap-made-plain/fail_sonnet_d.step --checks $(CHECKS)

hard-grade:
	uv run python hard/grade.py grade $(TASK) $(FILE) $(if $(ORDER),--order $(ORDER)) --sandbox $(SANDBOX) --checks $(CHECKS)

# One hard task on its own: the loader takes a folder of task folders, so the task is linked into runs/.
HARD_OUT = runs/hard__$(TASK)__$(HARNESS)__$(MODEL)
hard-run:
	@mkdir -p runs/hard-source/$(TASK) && ln -sfn $(CURDIR)/hard/tasks/$(TASK) runs/hard-source/$(TASK)/$(TASK)
	uv run frontiercad run --source runs/hard-source/$(TASK) --harness $(HARNESS) --model $(MODEL) $(if $(EFFORT),--effort $(EFFORT)) \
		--n $(N) --backend $(BACKEND) --wall-clock-s $(WALL_CLOCK_S) --out $(HARD_OUT)

hard-score:
	uv run python hard/grade.py score $(if $(filter-out runs/$(notdir $(SOURCE))__$(HARNESS)__$(MODEL),$(OUT)),$(OUT),$(HARD_OUT)) --sandbox $(SANDBOX) --checks $(CHECKS)

doctor:
	@VERSION=$(VERSION) scripts/doctor.sh
