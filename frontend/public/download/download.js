const platform = navigator.userAgentData?.platform || navigator.platform
const mac = /^mac/i.test(platform)
const ipad = navigator.maxTouchPoints > 1 && /Macintosh/i.test(navigator.userAgent)
const status = document.getElementById('status')
const installer = document.getElementById('universal')
const studio = document.getElementById('studio')

if (mac && !ipad) {
  status.textContent = 'Your macOS download should start automatically.'
  window.location.replace(installer.href)
} else {
  installer.hidden = true
  studio.hidden = false
  status.textContent = 'Use DroneLab in your browser on this device. Desktop installers are available for macOS.'
}
