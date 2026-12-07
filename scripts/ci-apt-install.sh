#!/usr/bin/env bash
# Install Debian packages for a CI job, retrying a stalled or failing mirror.
#
# Usage: scripts/ci-apt-install.sh PACKAGE...
#
# Each attempt runs `apt-get update` and `apt-get install` under its own time
# limits, so a stalled package mirror is retried inside the running job instead
# of failing it. Runs as root directly (container jobs) or through sudo.
# Override the defaults with UNI20_APT_ATTEMPTS, UNI20_APT_UPDATE_TIMEOUT and
# UNI20_APT_INSTALL_TIMEOUT (seconds).
set -euo pipefail

if [[ $# -eq 0 ]]; then
  echo "usage: $0 PACKAGE..." >&2
  exit 2
fi

attempts=${UNI20_APT_ATTEMPTS:-3}
update_timeout=${UNI20_APT_UPDATE_TIMEOUT:-120}
install_timeout=${UNI20_APT_INSTALL_TIMEOUT:-360}

as_root=()
if [[ $(id -u) -ne 0 ]]; then
  as_root=(sudo)
fi

apt_options=(
  -o Acquire::Retries=3
  -o Acquire::http::Timeout=30
  -o Acquire::https::Timeout=30
  -o DPkg::Lock::Timeout=60
)

for ((attempt = 1; attempt <= attempts; ++attempt)); do
  if timeout "$update_timeout" "${as_root[@]}" apt-get "${apt_options[@]}" update -y &&
     timeout "$install_timeout" "${as_root[@]}" env DEBIAN_FRONTEND=noninteractive \
       apt-get "${apt_options[@]}" install -y "$@"; then
    exit 0
  fi
  echo "::warning::apt attempt ${attempt} of ${attempts} failed or timed out" >&2
  if ((attempt < attempts)); then
    # An interrupted install can leave dpkg half-configured; repair before retrying.
    "${as_root[@]}" dpkg --configure -a || true
    sleep $((attempt * 15))
  fi
done

echo "::error::apt failed after ${attempts} attempts" >&2
exit 1
