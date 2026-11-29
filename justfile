set shell := ["bash", "-uc"]

default:
  @just --list

ray-up:
  helm repo add kuberay https://ray-project.github.io/kuberay-helm/ || true
  helm repo update
  helm upgrade --install kuberay-operator kuberay/kuberay-operator \
    --namespace ray-system --create-namespace -f ray/kuberay-values.yaml
  kubectl apply -f ray/ray-cluster-local.yaml

ray-down:
  kubectl delete -f ray/ray-cluster-local.yaml --ignore-not-found=true
  helm uninstall kuberay-operator --namespace ray-system || true

storage-up:
  kubectl apply -f storage/minio-deployment.yaml
  kubectl apply -f storage/qdrant-deployment.yaml
  kubectl apply -f storage/pgvector-deployment.yaml

run-e2e WORKDIR=".pipeline_run" VERSION="v1.1.0" MODE="sft":
  uv run --no-project --with pydantic --with boto3 --with httpx --with pyyaml python3 pipeline/orchestrator.py --workdir {{WORKDIR}} --version {{VERSION}} --mode {{MODE}}

run-grpo WORKDIR=".pipeline_run_grpo" VERSION="v1.2.0":
  uv run --no-project --with pydantic --with boto3 --with httpx --with pyyaml python3 pipeline/orchestrator.py --workdir {{WORKDIR}} --version {{VERSION}} --mode grpo

test:
  uv run --no-project --with pydantic --with boto3 --with httpx --with pyyaml --with pytest pytest -v tests/
