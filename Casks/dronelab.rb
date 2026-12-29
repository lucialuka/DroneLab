cask "dronelab" do
  arch arm: "arm64", intel: "x64"

  version "1.4.2"
  sha256 arm:   "654726f93fff45670ff8d030ade294c5331c80ca1cb2ff8ffcd39863b9392325",
         intel: "d4cdb645831b27586936652fad8722bddab62c4243b2f4ad3f415f7d35fbedd2"

  url "https://github.com/lucialuka/DroneLab/releases/download/v#{version}/DroneLab-#{version}-#{arch}.dmg"
  name "DroneLab"
  desc "3D robotics simulator for flight, ground and marine vehicles"
  homepage "https://dronelab.lucaf.me/"

  auto_updates true
  depends_on macos: :monterey

  app "DroneLab.app"

  caveats <<~EOS
    This community build is ad-hoc signed and has not been notarized by Apple.
    macOS may block it. See https://github.com/lucialuka/DroneLab/blob/main/docs/DESKTOP.md
    or use Web Studio at https://dronelab-web.lucaf.me/.
  EOS
end
