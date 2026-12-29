// Direct links stay usable if JavaScript, automatic downloads or the GitHub API are unavailable.
const platform = navigator.userAgentData?.platform || navigator.platform
const ipad = navigator.maxTouchPoints > 1 && /Macintosh/i.test(navigator.userAgent)
const status = document.getElementById('status')
const installer = document.getElementById('universal')

if (/^mac/i.test(platform) && !ipad) {
  status.textContent = 'Your universal DMG should start downloading automatically. If it doesn’t, use the link below.'
  window.addEventListener('load', () => window.location.replace(installer.href), { once: true })
} else {
  status.textContent = 'The desktop app requires macOS 12 or later. You can use Web Studio on this device.'
  document.getElementById('studio').classList.add('download')
  installer.classList.remove('download')
}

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
      setTimeout(() => { button.textContent = label }, 2500)
    })
  }
}
