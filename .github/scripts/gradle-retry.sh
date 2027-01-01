#!/usr/bin/env bash
# Retry Gradle only for transient repository/network failures (for example Maven
# Central HTTP 429). Real compilation and test failures fail immediately.
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "Usage: gradle-retry.sh <gradle command and arguments...>" >&2
  exit 2
fi

log_file="$(mktemp)"
trap 'rm -f "$log_file"' EXIT

for attempt in 1 2 3 4 5; do
  echo "Gradle attempt ${attempt}/5: $*"
  set +e
  "$@" >"$log_file" 2>&1
  status=$?
  set -e
  cat "$log_file"

  if [[ "$status" -eq 0 ]]; then
    exit 0
  fi

  if ! grep -Eqi 'HTTP[^0-9]*429|status code 429|Too Many Requests|Could not (GET|HEAD)|Read timed out|Connection reset|UnknownHostException|Temporary failure in name resolution|502 Bad Gateway|503 Service Unavailable|504 Gateway Time-out' "$log_file"; then
    echo "Gradle failed for a non-transient reason; not retrying." >&2
    exit "$status"
  fi

  if [[ "$attempt" -eq 5 ]]; then
    echo "Gradle still cannot reach a dependency repository after 5 attempts." >&2
    exit "$status"
  fi

  delay=$((attempt * 20))
  echo "Transient dependency/network failure detected; retrying in ${delay}s..." >&2
  sleep "$delay"
done
