'use strict';

(function () {
  const bridge = window.dronelabDesktop;
  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme === 'light' ? 'light' : 'dark';
  }

  applyTheme(new URLSearchParams(window.location.search).get('theme'));
  bridge.onThemeChanged(applyTheme);

  const message = document.getElementById('message');
  const progress = document.getElementById('progress');
  const actions = document.getElementById('actions');

  function render(status) {
    const failed = status.state === 'failed';
    progress.hidden = failed;
    actions.hidden = !failed;
    if (failed) message.textContent = status.message || 'DroneLab could not start.';
    else if (status.state === 'restarting') message.textContent = 'Restarting DroneLab…';
    else message.textContent = 'Starting DroneLab…';
  }

  document.getElementById('retry').addEventListener('click', () => bridge.retryEngine());
  document.getElementById('logs').addEventListener('click', () => bridge.openLogsFolder());
  bridge.onEngineStatus(render);
  bridge.getEngineStatus().then(render);
})();
