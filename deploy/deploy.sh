#!/bin/bash
# ─────────────────────────────────────────────────────────────────────
# MLOps Deployment Script
# ─────────────────────────────────────────────────────────────────────
# Automates: build → push → deploy to EC2
#
# Usage:
#   ./deploy/deploy.sh
#
# Required environment variables:
#   DOCKER_USERNAME  — Docker Hub username
#   EC2_HOST         — EC2 public IP or DNS
#   EC2_USER         — SSH user (default: ubuntu)
#   EC2_SSH_KEY      — Path to PEM key file
#
# Optional:
#   IMAGE_NAME       — Docker image name (default: mlops-service)
#   IMAGE_TAG        — Docker image tag (default: latest)
# ─────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────
DOCKER_USERNAME="${DOCKER_USERNAME:?'DOCKER_USERNAME not set'}"
EC2_HOST="${EC2_HOST:?'EC2_HOST not set'}"
EC2_USER="${EC2_USER:-ubuntu}"
EC2_SSH_KEY="${EC2_SSH_KEY:?'EC2_SSH_KEY not set'}"

IMAGE_NAME="${IMAGE_NAME:-mlops-service}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
FULL_IMAGE="${DOCKER_USERNAME}/${IMAGE_NAME}"
GIT_SHA=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")

CONTAINER_NAME="mlops-service"
PORT=8000

echo "═══════════════════════════════════════════════════════════"
echo "  MLOps Deployment Script"
echo "═══════════════════════════════════════════════════════════"
echo "  Image     : ${FULL_IMAGE}:${IMAGE_TAG}"
echo "  Git SHA   : ${GIT_SHA}"
echo "  EC2 Host  : ${EC2_HOST}"
echo "  EC2 User  : ${EC2_USER}"
echo "═══════════════════════════════════════════════════════════"

# ── Step 1: Build Docker Image ───────────────────────────────────────
echo ""
echo "▶ Step 1: Building Docker image..."
docker build -t "${FULL_IMAGE}:${IMAGE_TAG}" -t "${FULL_IMAGE}:${GIT_SHA}" .
echo "✓ Image built successfully."

# ── Step 2: Push to Docker Hub ───────────────────────────────────────
echo ""
echo "▶ Step 2: Pushing image to Docker Hub..."
docker push "${FULL_IMAGE}:${IMAGE_TAG}"
docker push "${FULL_IMAGE}:${GIT_SHA}"
echo "✓ Image pushed successfully."

# ── Step 3: Deploy to EC2 ───────────────────────────────────────────
echo ""
echo "▶ Step 3: Deploying to EC2 (${EC2_HOST})..."

ssh -o StrictHostKeyChecking=no -i "${EC2_SSH_KEY}" "${EC2_USER}@${EC2_HOST}" << REMOTE_COMMANDS
    echo "  → Pulling latest image..."
    docker pull ${FULL_IMAGE}:${IMAGE_TAG}

    echo "  → Stopping old container (if running)..."
    docker stop ${CONTAINER_NAME} 2>/dev/null || true
    docker rm ${CONTAINER_NAME} 2>/dev/null || true

    echo "  → Starting new container..."
    docker run -d \
        --name ${CONTAINER_NAME} \
        --restart unless-stopped \
        -p ${PORT}:${PORT} \
        ${FULL_IMAGE}:${IMAGE_TAG}

    echo "  → Waiting for service to start..."
    sleep 5

    echo "  → Verifying deployment..."
    curl -sf http://localhost:${PORT}/health && echo " ✓ Health check passed!" || echo " ✗ Health check failed!"
REMOTE_COMMANDS

# ── Step 4: Verify from local machine ───────────────────────────────
echo ""
echo "▶ Step 4: Verifying from local machine..."
sleep 2
HTTP_CODE=$(curl -s -o /dev/null -w "%{http_code}" "http://${EC2_HOST}:${PORT}/health" 2>/dev/null || echo "000")

if [ "${HTTP_CODE}" = "200" ]; then
    echo "✓ Deployment verified! HTTP ${HTTP_CODE} from http://${EC2_HOST}:${PORT}/health"
else
    echo "⚠ Verification returned HTTP ${HTTP_CODE}. Check EC2 security group and container logs."
fi

echo ""
echo "═══════════════════════════════════════════════════════════"
echo "  Deployment Complete!"
echo "  API:     http://${EC2_HOST}:${PORT}"
echo "  Health:  http://${EC2_HOST}:${PORT}/health"
echo "  Predict: http://${EC2_HOST}:${PORT}/predict"
echo "  Metrics: http://${EC2_HOST}:${PORT}/metrics"
echo "═══════════════════════════════════════════════════════════"
