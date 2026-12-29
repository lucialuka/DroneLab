#!/bin/bash
# DroneLab community installer. Works with the Bash shipped with macOS.
# The final invocation is deliberately last so a truncated pipe cannot start an install.
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin

fail() { printf 'DroneLab: %s\n' "$*" >&2; exit 1; }

cleanup() {
  if [[ "$mounted" == 1 ]]; then
    hdiutil detach "$work/volume" -quiet || {
      printf 'Eject the DroneLab volume before removing %s\n' "$work" >&2
      return
    }
  fi
  # Only the private temporary directory created for this invocation is disposable.
  if [[ "$work" == "$appdir"/.dronelab-install.???????? && -d "$work" && ! -L "$work" ]]; then
    /bin/rm -r -- "$work"
  fi
}

install_dronelab() {
  version=1.4.2
  appdir="$HOME/Applications"
  image=
  custom=0
  while (( $# )); do
    case "$1" in
      --app-dir) appdir=${2:?Expected an installation directory}; custom=1; shift 2 ;;
      --dmg) image=${2:?Expected a DMG path}; shift 2 ;;
      -h|--help)
        printf 'Usage: bash install-macos.sh [--app-dir /absolute/path] [--dmg /path/to/native.dmg]\n'
        return ;;
      *) fail "Unknown option $1" ;;
    esac
  done

  [[ "$(uname -s)" == Darwin ]] || fail "Requires macOS. Web Studio is at https://dronelab-web.lucaf.me/."
  major=$(sw_vers -productVersion | cut -d. -f1)
  [[ "$major" -ge 12 ]] || fail "Requires macOS 12 or later."
  [[ "$appdir" == /* && "$appdir" != / ]] || fail "Choose an absolute application directory."
  appdir=${appdir%/}
  target="$appdir/DroneLab.app"
  if [[ -e "$target" || -L "$target" || ( "$custom" == 0 && -e /Applications/DroneLab.app ) ]]; then
    fail "DroneLab is already installed. Use DroneLab → Check for Updates → Update and Restart."
  fi

  # Prefer the native Apple silicon build even when Terminal runs under Rosetta.
  arch=$(uname -m)
  if [[ "$(sysctl -in hw.optional.arm64 2>/dev/null || true)" == 1 ]]; then arch=arm64; fi
  case "$arch" in
    arm64) expected=654726f93fff45670ff8d030ade294c5331c80ca1cb2ff8ffcd39863b9392325 ;;
    x86_64) arch=x64; expected=d4cdb645831b27586936652fad8722bddab62c4243b2f4ad3f415f7d35fbedd2 ;;
    *) fail "Unsupported Mac architecture $arch" ;;
  esac
  printf 'DroneLab %s (%s) is a community build. Apple has not notarized it.\n' "$version" "$arch"
  mkdir -p "$appdir"
  mounted=0
  work=$(mktemp -d "$appdir/.dronelab-install.XXXXXXXX")
  trap cleanup EXIT
  trap 'exit 130' HUP INT TERM

  if [[ -z "$image" ]]; then
    filename="DroneLab-$version-$arch.dmg"
    image="$work/$filename"
    curl --proto '=https' --proto-redir '=https' --fail --show-error --location --retry 3 \
      --connect-timeout 20 --output "$image" \
      "https://github.com/lucialuka/DroneLab/releases/download/v$version/$filename"
  fi
  [[ -f "$image" ]] || fail "The installer image was not found."
  actual=$(shasum -a 256 < "$image" | cut -d' ' -f1)
  [[ "$actual" == "$expected" ]] || fail "SHA-256 mismatch. No application was installed."
  printf 'Verified SHA-256. Checking the application bundle…\n'
  mkdir "$work/volume"
  hdiutil attach -readonly -nobrowse -noautoopen -mountpoint "$work/volume" "$image" -quiet
  mounted=1
  source_app="$work/volume/DroneLab.app"
  [[ -d "$source_app" && ! -L "$source_app" ]] || fail "Missing DroneLab.app."
  found=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$source_app/Contents/Info.plist")
  [[ "$found" == "$version" ]] || fail "Unexpected application version."
  ditto "$source_app" "$work/DroneLab.app"
  codesign --verify --deep --strict -R '=identifier "com.lucialuka.dronelab.desktop"' "$work/DroneLab.app"
  [[ ! -e "$target" && ! -L "$target" ]] || fail "An installation already exists."
  mv -n "$work/DroneLab.app" "$appdir/"
  [[ ! -e "$work/DroneLab.app" ]] || fail "Could not install without replacing an existing app."
  printf 'Installed %s\nOpen DroneLab in Finder. macOS may ask for approval.\n' "$target"
  printf 'First-launch help: https://github.com/lucialuka/DroneLab/blob/main/docs/DESKTOP.md\n'
}

install_dronelab "$@"
