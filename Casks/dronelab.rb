cask "dronelab" do
  arch arm: "arm64", intel: "x64"

  version "1.4.1"
  sha256 arm:   "61de52a56f5e16e26c2d12e286705333a2ee96b9b5a74fc65d3d949e3dd8a556",
         intel: "78b78987fe5bec4047d721fabb931f7d2093ae12ef70d589a9e3c347c16917d4"

  url "https://github.com/lucialuka/DroneLab/releases/download/v#{version}/DroneLab-#{version}-#{arch}.dmg"
  name "DroneLab"
  desc "3D robotics simulator for flight, ground and marine vehicles"
  homepage "https://github.com/lucialuka/DroneLab"

  auto_updates true
  depends_on macos: :monterey

  app "DroneLab.app"

  caveats <<~EOS
    This community build is ad-hoc signed and has not been notarized by Apple.
    macOS may block it. See https://github.com/lucialuka/DroneLab/blob/main/docs/DESKTOP.md
    or use Web Studio at https://lucaf.me/DroneLab/.
  EOS
end
