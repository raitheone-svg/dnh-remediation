#!/usr/bin/env bash
# Deploy the microservice benchmark, Chaos Mesh, and Prometheus.
set -euo pipefail
# 1. Online Boutique (Apache-2.0) microservice demo
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/microservices-demo/main/release/kubernetes-manifests.yaml
# 2. Chaos Mesh (Apache-2.0) fault injection
helm repo add chaos-mesh https://charts.chaos-mesh.org
helm repo update
helm upgrade --install chaos-mesh chaos-mesh/chaos-mesh \
  -n chaos-mesh --create-namespace --set dashboard.create=true
# 3. Prometheus stack for availability/latency/MTTR telemetry
helm repo add prometheus-community https://prometheus-community.github.io/helm-charts
helm upgrade --install kps prometheus-community/kube-prometheus-stack \
  -n monitoring --create-namespace
echo "Testbed installed. Wait for pods: kubectl get pods -A -w"
