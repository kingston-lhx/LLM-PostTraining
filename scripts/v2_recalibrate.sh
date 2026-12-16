#!/bin/bash
set -eu
for i in {1..30}; do
 if [[ -s outputs/v2/dev01/exit ]]; then sleep 5; exec bash scripts/v2_dev.sh dev02; fi
 sleep 10
done
exit 2
