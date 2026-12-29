// Direct latest-release links stay usable even if JavaScript, automatic downloads, or the GitHub API are unavailable.
const platform = navigator.userAgentData?.platform || navigator.platform || ''
const ipad = navigator.maxTouchPoints > 1 && /Macintosh/i.test(navigator.userAgent)
const isMac = /^mac/i.test(platform) && !ipad

const status = document.getElementById('status')
const universal = document.getElementById('universal')
const arm64 = document.getElementById('arm64')
const x64 = document.getElementById('x64')
const studio = document.getElementById('studio')
const checksums = document.getElementById('checksums')
const releaseNotes = document.getElementById('release-notes')
const scriptLink = document.getElementById('script-link')
const curlCode = document.getElementById('curl-code')

function formatMiB(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return ''
  return `${Math.round(bytes / (1024 * 1024))} MiB`
}

function triggerDownload(href, filename) {
  const link = document.createElement('a')
  link.href = href
  link.download = filename
  link.rel = 'noopener'
  link.style.display = 'none'
  document.body.appendChild(link)
  link.click()
  window.setTimeout(() => link.remove(), 150)
}

if (isMac) {
  status.textContent = 'Your universal DMG should start downloading automatically. If it doesn’t, use the link below.'
  window.addEventListener('load', () => {
    triggerDownload(universal.href, 'DroneLab-macOS-universal.dmg')
  }, { once: true })
} else {
  status.textContent = 'The desktop app requires macOS 12 or later. You can open Web Studio on this device.'
  studio.classList.add('download')
  universal.classList.remove('download')
}

fetch('https://api.github.com/repos/lucialuka/DroneLab/releases/latest', {
  headers: { Accept: 'application/vnd.github+json' },
})
  .then((res) => (res.ok ? res.json() : null))
  .then((data) => {
    if (!data || !Array.isArray(data.assets)) return
    const tag = typeof data.tag_name === 'string' ? data.tag_name.trim() : ''
    if (tag) {
      if (data.html_url) releaseNotes.href = data.html_url
      scriptLink.href = `https://github.com/lucialuka/DroneLab/blob/${encodeURIComponent(tag)}/scripts/install-macos.sh`
      curlCode.textContent = `curl -fsSL https://raw.githubusercontent.com/lucialuka/DroneLab/${tag}/scripts/install-macos.sh | /bin/bash`
    }
    const armAsset = data.assets.find((a) => a.name === 'DroneLab-macOS-arm64.dmg')
    const x64Asset = data.assets.find((a) => a.name === 'DroneLab-macOS-x64.dmg')
    const uniAsset = data.assets.find((a) => a.name === 'DroneLab-macOS-universal.dmg')
    const sumAsset = data.assets.find((a) => a.name === 'SHA256SUMS.txt')
    if (uniAsset?.browser_download_url) universal.href = uniAsset.browser_download_url
    if (armAsset?.browser_download_url) {
      arm64.href = armAsset.browser_download_url
      const size = formatMiB(armAsset.size)
      if (size) arm64.textContent = `Apple silicon · ${size}`
    }
    if (x64Asset?.browser_download_url) {
      x64.href = x64Asset.browser_download_url
      const size = formatMiB(x64Asset.size)
      if (size) x64.textContent = `Intel · ${size}`
    }
    if (sumAsset?.browser_download_url) checksums.href = sumAsset.browser_download_url
  })
  .catch(() => {
    // Keep static /releases/latest/download fallback links intact.
  })

if (navigator.clipboard?.writeText) {
  for (const button of document.querySelectorAll('.copy')) {
    const label = button.textContent
    button.hidden = false
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(button.previousElementSibling.textContent)
        button.textContent = 'Copied'
      } catch {
        button.textContent = 'Select and copy the command above'
      }
      window.setTimeout(() => {
        button.textContent = label
      }, 2500)
    })
  }
}
