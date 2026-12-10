#!/bin/bash
# Deploy single hand with checkpoint
# Left hand loads from LeftAllegroHandDigitContactHora
#
# Usage:
#   ./scripts/deploy_one_hand.sh CACHE [Hydra overrides...]
#
# Example:
#   ./scripts/deploy_one_hand.sh my_experiment
#
# Checkpoint path:
#   outputs/LeftAllegroHandDigitContactHora/<cache>/stage2_nn/best.pth

CACHE=$1

if [ -z "$CACHE" ]; then
    echo "Usage: $0 <cache_name>"
    echo ""
    echo "Example:"
    echo "  $0 my_experiment"
    echo ""
    echo "Checkpoint path:"
    echo "  outputs/LeftAllegroHandDigitContactHora/<cache_name>/stage2_nn/best.pth"
    exit 1
fi

CHECKPOINT="outputs/LeftAllegroHandDigitContactHora/${CACHE}/stage2_nn/best.pth"

echo "🧠 Single hand deployment"
echo "   Cache: ${CACHE}"
echo "   Checkpoint: ${CHECKPOINT}"
echo ""

# Verify checkpoint exists
if [ ! -f "${CHECKPOINT}" ]; then
    echo "❌ Error: Checkpoint not found: ${CHECKPOINT}"
    exit 1
fi

echo "✓ Checkpoint found"
echo ""
echo "Starting deployment..."

shift
python run.py task=LeftAllegroHandDigitContactHora checkpoint="${CHECKPOINT}" "$@"
