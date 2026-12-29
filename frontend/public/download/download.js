const platform = navigator.userAgentData?.platform || navigator.platform
const mac = /^mac/i.test(platform)
const ipad = navigator.maxTouchPoints > 1 && /Macintosh/i.test(navigator.userAgent)
const status = document.getElementById('status')
const installer = document.getElementById('universal')
const studio = document.getElementById('studio')

const links = document.getElementById('platforms')

async function offerInstaller() {
  if (!mac || ipad) {
    status.textContent = 'Use DroneLab in your browser on this device. Desktop installers require macOS 12 or later.'
    return
  }
  try {
    const response = await fetch('https://api.github.com/repos/lucialuka/DroneLab/releases/latest', {
      signal: AbortSignal.timeout(8000),
    })
    if (!response.ok) throw new Error('Release lookup failed')
    const release = await response.json()
    const match = /^desktop-v(\d+)\.(\d+)\.(\d+)$/.exec(release.tag_name)
    const files = new Set(release.assets.map(asset => asset.name))
    // The Developer ID / Gatekeeper release gate was introduced after 1.4.0.
    const available = match && (+match[1] > 1 || (+match[1] === 1 && (+match[2] > 4 ||
      (+match[2] === 4 && +match[3] >= 1)))) && !release.prerelease && !release.draft &&
      ['arm64','x64','universal'].every(arch => files.has('DroneLab-macOS-' + arch + '.dmg'))
    if (!available) {
      status.textContent = 'The latest Mac installer predates our signing checks. Use Web Studio while the signed build is pending.'
      return
    }
    const base = 'https://github.com/lucialuka/DroneLab/releases/download/' + match[0] + '/'
    for (const link of document.querySelectorAll('[data-arch]')) {
      link.href = base + 'DroneLab-macOS-' + link.dataset.arch + '.dmg'
    }
    installer.hidden = false
    links.hidden = false
    studio.hidden = true
    status.textContent = 'Your macOS download for ' + match[0].slice(8) + ' should start automatically.'
    window.location.replace(installer.href)
  } catch {
    status.textContent = 'We could not check the current Mac release. Try again or open Web Studio.'
  }
}

void offerInstaller()
