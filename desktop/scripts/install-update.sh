#!/bin/sh
set -eu

app_pid=$1
installed_app=$2
stage=$3
workspace=$4
profile=$5
staged_app="$stage/DroneLab.app"
swap="$stage/dronelab-swap-app"

cleanup=true
trap 'if [ "$cleanup" = true ]; then /bin/rm -rf -- "$stage"; fi' EXIT

reopen() {
  /usr/bin/open -n -a "$installed_app" --env "DRONELAB_HOME=$workspace" \
    --args "--user-data-dir=$profile" "$@"
}

# The app and its engine must have stopped before exchanging the bundles.
seconds=0
while kill -0 "$app_pid" 2>/dev/null; do
  if [ "$seconds" -ge 60 ]; then
    echo "Timed out waiting for DroneLab to quit"
    exit 1
  fi
  /bin/sleep 1
  seconds=$((seconds + 1))
done

if ! "$swap" "$installed_app" "$staged_app"; then
  reopen --dronelab-update-failed
  exit 1
fi

if reopen; then
  echo "DroneLab update installed"
  exit 0
fi

echo "Unable to open the update, restoring the previous bundle"
if "$swap" "$installed_app" "$staged_app"; then
  reopen --dronelab-update-failed
else
  cleanup=false
  echo "The previous app is still available at $staged_app"
fi
exit 1
