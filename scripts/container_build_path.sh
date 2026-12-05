#!/bin/bash
# Sourced only by the image builder. Do not modify installed wrappers or images.
decisionlift_control_bin="${DECISIONLIFT_BUILD_PYTHON:?Absolute controller interpreter required}"
decisionlift_control_bin="${decisionlift_control_bin%/*}"
decisionlift_clean_path=""
IFS=: read -r -a decisionlift_build_path_parts <<< "$PATH"
for decisionlift_path_part in "${decisionlift_build_path_parts[@]}"; do
    if [[ -n "$decisionlift_path_part" && "$decisionlift_path_part" != "$decisionlift_control_bin" ]]; then
        decisionlift_clean_path="${decisionlift_clean_path:+$decisionlift_clean_path:}$decisionlift_path_part"
    fi
done
export PATH="$decisionlift_clean_path"
export TERM="${TERM:-dumb}"
hash -r
