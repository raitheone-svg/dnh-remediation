#!/usr/bin/env bash
# Create a local Kubernetes-in-Docker cluster for the DNH chaos testbed.
set -euo pipefail
CLUSTER="${CLUSTER:-dnh}"
if ! command -v kind >/dev/null; then echo "kind not found: https://kind.sigs.k8s.io/"; exit 1; fi
kind create cluster --name "$CLUSTER" --wait 120s
kubectl cluster-info --context "kind-${CLUSTER}"
echo "Cluster '${CLUSTER}' ready."
