(() => {
  const api = window.dronelabDesktop;
  if (!api) return;

  const state = {
    config: null,
    status: null,
    updater: null,
    compat: null,
    layout: {
      viewMode: 'launcher',
      sidebarCollapsed: false,
      sidebarWidth: 296,
      panelLoaded: false,
      panelFailureReason: null,
    },
    setupProgress: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function formatTime(iso) {
    if (!iso) return '—';
    try {
      const d = new Date(iso);
      return d.toLocaleTimeString([], { hour12: false });
    } catch {
      return iso;
    }
  }

  function appendLogTo(container, entry) {
    if (!container) return;
    const line = document.createElement('div');
    line.className = `log-line ${entry.level || 'info'}`;
    line.innerHTML =
      `<span class="log-ts">${escapeHtml(formatTime(entry.timestamp))}</span>` +
      `<span class="log-src">[${escapeHtml(entry.source || 'system')}]</span>` +
      `<span>${escapeHtml(entry.message || '')}</span>`;
    container.appendChild(line);
    while (container.childNodes.length > 250) {
      container.removeChild(container.firstChild);
    }
    container.scrollTop = container.scrollHeight;
  }

  function renderLayout() {
    const appEl = $('app');
    const collapsed = Boolean(state.layout.sidebarCollapsed);
    appEl.classList.toggle('sidebar-collapsed', collapsed);
    $('sidebar-toggle-icon').textContent = collapsed ? '⟩' : '⟨';

    const mode = state.layout.viewMode || 'launcher';
    document.querySelectorAll('.nav-item').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === mode);
    });

    ['panel', 'launcher', 'wizard', 'settings'].forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.hidden = mode !== v;
    });

    const failureBanner = $('banner-failure');
    if (state.layout.panelFailureReason && mode !== 'panel') {
      failureBanner.hidden = false;
      $('banner-failure-msg').textContent = state.layout.panelFailureReason;
    } else {
      failureBanner.hidden = true;
    }
  }

  function renderConfig() {
    const cfg = state.config;
    if (!cfg) return;

    const select = $('profile-select');
    select.innerHTML = '';
    for (const p of cfg.profiles || []) {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = p.name;
      if (p.id === cfg.activeProfileId) opt.selected = true;
      select.appendChild(opt);
    }

    const active = (cfg.profiles || []).find((p) => p.id === cfg.activeProfileId) || cfg.profiles[0];
    if (active) {
      $('profile-mode-desc').textContent = active.description || '';
      $('launcher-profile-name').textContent = active.name;
      $('launcher-profile-desc').textContent = active.description || '';
      $('launcher-profile-pill').textContent = active.mode;
    }

    $('launcher-repo-path').textContent = cfg.repoPath || 'Not configured';
    $('setting-repo-path').value = cfg.repoPath || '';
    $('setting-repo-branch').value = cfg.repoBranch || 'main';
    $('setting-autostart').checked = Boolean(cfg.autoStartLocalStack);
    $('setting-autocheck').checked = cfg.autoCheckUpdates !== false;
    $('setting-channel').value = cfg.updateChannel || 'stable';
  }

  function renderStatus() {
    const st = state.status;
    if (!st) return;

    const uiDot = $('dot-ui');
    const apiDot = $('dot-api');
    uiDot.className = `dot ${st.uiReachable ? 'online' : 'offline'}`;
    apiDot.className = `dot ${st.apiReachable ? 'online' : 'offline'}`;

    $('text-ui').textContent = st.uiReachable
      ? `Online${st.uiLatencyMs != null ? ` (${st.uiLatencyMs}ms)` : ''}`
      : 'Offline';
    $('text-api').textContent = st.apiReachable
      ? `Online${st.apiLatencyMs != null ? ` (${st.apiLatencyMs}ms)` : ''}`
      : 'Offline';
    $('text-mode-badge').textContent = st.mode;

    const verLabel = [st.backendVersion, st.backendCommit ? st.backendCommit.slice(0, 7) : null]
      .filter(Boolean)
      .join(' · ');
    if (verLabel) {
      $('row-backend-ver').hidden = false;
      $('text-backend-ver').textContent = verLabel;
      $('launcher-backend-ver').textContent = verLabel;
    } else {
      $('row-backend-ver').hidden = true;
      $('launcher-backend-ver').textContent = '—';
    }

    $('panel-loading-url').textContent = st.uiUrl;
    $('launcher-ui-url').textContent = st.uiUrl;
    $('launcher-health-url').textContent = st.healthUrl;
    $('launcher-checked-at').textContent = `Synced ${formatTime(st.checkedAt)}`;

    const metricUi = $('metric-ui');
    metricUi.textContent = st.uiReachable ? 'Online' : 'Offline';
    metricUi.className = `metric-value ${st.uiReachable ? 'online' : 'offline'}`;
    $('metric-ui-latency').textContent = st.uiLatencyMs != null ? `${st.uiLatencyMs} ms` : 'Unreachable';

    const metricApi = $('metric-api');
    metricApi.textContent = st.apiReachable ? 'Online' : 'Offline';
    metricApi.className = `metric-value ${st.apiReachable ? 'online' : 'offline'}`;
    $('metric-api-latency').textContent = st.apiLatencyMs != null ? `${st.apiLatencyMs} ms` : 'Unreachable';

    $('launcher-ownership').textContent =
      st.mode === 'cloud'
        ? 'Hosted Cloud'
        : st.managed
        ? 'Managed by DroneLab Desktop'
        : st.uiReachable || st.apiReachable
        ? 'External local process (./start.sh)'
        : 'Stopped';

    $('launcher-last-error').textContent = st.lastError || 'None';

    const isCloud = st.mode === 'cloud';
    const isAttach = st.mode === 'attach';
    $('btn-sidebar-start').disabled = isCloud || isAttach;
    $('btn-launcher-start').disabled = isCloud || isAttach;
    $('btn-sidebar-stop').disabled = !st.managed;
    $('btn-launcher-stop').disabled = !st.managed;
    $('btn-sidebar-sync').disabled = isCloud;
    $('btn-launcher-sync').disabled = isCloud;

    const repoWarn = $('launcher-repo-warning');
    if (st.mode === 'managed' && !st.repoValid && st.repoValidationReason) {
      repoWarn.hidden = false;
      repoWarn.textContent = st.repoValidationReason;
    } else {
      repoWarn.hidden = true;
    }
  }

  function renderUpdater() {
    const u = state.updater;
    if (!u) return;

    $('shell-version-badge').textContent = `v${u.shellVersion}`;
    $('setting-shell-ver').textContent = u.shellVersion;
    $('setting-update-status').textContent = u.availableVersion
      ? `${u.status} (v${u.availableVersion})`
      : u.status;
    $('setting-auto-install').textContent = u.canAutoInstall
      ? 'Yes (Developer ID signed)'
      : 'Manual DMG download (unsigned build)';
    $('setting-upstream-commit').textContent = u.remoteRepoCommit
      ? `${u.remoteRepoCommit.sha} — ${u.remoteRepoCommit.message}`
      : 'Offline / unchecked';

    const dot = $('dot-update');
    const pill = $('text-update-pill');
    const banner = $('banner-update');

    if (u.status === 'available' || u.status === 'downloaded') {
      dot.className = 'dot warn';
      pill.textContent = `v${u.availableVersion} available`;
      banner.hidden = false;
      $('banner-update-title').textContent =
        u.status === 'downloaded'
          ? `DroneLab v${u.availableVersion} Ready to Install`
          : `DroneLab v${u.availableVersion} Available`;
      $('banner-update-msg').textContent = u.canAutoInstall
        ? 'Click to download and install the desktop shell update.'
        : 'Unsigned macOS build: click to open GitHub Releases and download the latest DMG.';
      $('btn-banner-update-action').textContent =
        u.status === 'downloaded' ? 'Restart & Install' : u.canAutoInstall ? 'Download Update' : 'Open Releases';
    } else if (u.status === 'downloading') {
      dot.className = 'dot neutral';
      pill.textContent = `Downloading ${u.progressPercent ?? 0}%`;
      banner.hidden = false;
      $('banner-update-title').textContent = 'Downloading Shell Update…';
      $('banner-update-msg').textContent = `Progress: ${u.progressPercent ?? 0}%`;
      $('btn-banner-update-action').textContent = 'Downloading…';
    } else if (u.status === 'checking') {
      dot.className = 'dot neutral';
      pill.textContent = 'Checking…';
      banner.hidden = true;
    } else {
      dot.className = 'dot online';
      pill.textContent = 'Up to date';
      banner.hidden = true;
    }
  }

  function renderCompat() {
    const c = state.compat;
    if (!c) return;
    $('setting-compat-status').textContent = `${c.status} (min v${c.minShellVersion}, rec v${c.recommendedShellVersion})`;
    const banner = $('banner-compat');
    if (c.status === 'compatible') {
      banner.hidden = true;
    } else {
      banner.hidden = false;
      banner.className = `banner ${c.status === 'upgrade-required' ? 'danger' : 'warn'}`;
      $('banner-compat-title').textContent =
        c.status === 'upgrade-required' ? 'Desktop Shell Upgrade Required' : 'Desktop Shell Upgrade Recommended';
      $('banner-compat-msg').textContent = c.message || '';
    }
  }

  function renderDependencies(result) {
    const list = $('deps-list');
    list.innerHTML = '';
    const pill = $('deps-summary-pill');
    pill.textContent = result.allOk ? 'All Ready' : 'Action Needed';
    pill.className = `mini-pill ${result.allOk ? 'ok' : 'warn'}`;

    for (const item of result.items) {
      const card = document.createElement('div');
      card.className = 'dep-item';
      const ok = item.found && item.versionOk;
      const statusText = ok
        ? `v${item.version || 'ok'}`
        : item.found
        ? `v${item.version} (need ${item.minVersion}+)`
        : 'Not found';
      card.innerHTML =
        `<div class="dep-head"><strong>${escapeHtml(item.label)}</strong>` +
        `<span class="mini-pill ${ok ? 'ok' : 'danger'}">${escapeHtml(statusText)}</span></div>` +
        `<div class="muted-caption">${escapeHtml(item.hint)}</div>`;
      if (!ok) {
        const linkBtn = document.createElement('button');
        linkBtn.className = 'dep-link';
        linkBtn.textContent = `Download ${item.label} →`;
        linkBtn.addEventListener('click', () => void api.openExternal(item.installUrl));
        card.appendChild(linkBtn);
      }
      list.appendChild(card);
    }
  }

  function renderSetupProgress(progress) {
    state.setupProgress = progress;
    const pill = $('wizard-state-pill');
    pill.textContent = progress.running
      ? 'Running…'
      : progress.completed
      ? 'Completed'
      : progress.error
      ? 'Failed'
      : 'Idle';
    pill.className = `mini-pill ${progress.completed ? 'ok' : progress.error ? 'danger' : ''}`;

    $('btn-wizard-start').disabled = progress.running;
    $('btn-wizard-cancel').disabled = !progress.running;

    const errBox = $('wizard-error');
    if (progress.error) {
      errBox.hidden = false;
      errBox.textContent = progress.error;
    } else {
      errBox.hidden = true;
    }

    for (const [stepId, info] of Object.entries(progress.steps || {})) {
      const row = document.querySelector(`.wizard-step[data-step="${stepId}"]`);
      if (!row) continue;
      row.querySelector('.step-msg').textContent = info.message || info.status;
      const badge = row.querySelector('.step-status');
      badge.textContent = info.status;
      badge.className = `step-status mini-pill ${
        info.status === 'done' || info.status === 'skipped'
          ? 'ok'
          : info.status === 'error'
          ? 'danger'
          : info.status === 'running'
          ? 'warn'
          : ''
      }`;
    }
  }

  async function refreshCompat() {
    state.compat = await api.checkCompat();
    renderCompat();
  }

  async function checkDeps() {
    $('deps-summary-pill').textContent = 'Checking…';
    const res = await api.checkDependencies();
    renderDependencies(res);
  }

  async function handleViewNav(view) {
    if (view === 'panel') {
      await api.openPanel();
      return;
    }
    const nextLayout = await api.setViewMode(view);
    state.layout = nextLayout;
    renderLayout();
    if (view === 'wizard') {
      void checkDeps();
    } else if (view === 'settings') {
      void refreshCompat();
    }
  }

  // Wire UI events
  document.querySelectorAll('.nav-item').forEach((btn) => {
    btn.addEventListener('click', () => void handleViewNav(btn.dataset.view));
  });

  $('btn-toggle-sidebar').addEventListener('click', async () => {
    state.layout = await api.toggleSidebar();
    renderLayout();
  });

  $('profile-select').addEventListener('change', async (e) => {
    state.config = await api.switchProfile(e.target.value);
    renderConfig();
    state.status = await api.getRuntimeStatus();
    renderStatus();
    void refreshCompat();
  });

  $('btn-sidebar-open').addEventListener('click', () => void api.openPanel());
  $('btn-launcher-open').addEventListener('click', () => void api.openPanel());
  $('btn-failure-retry').addEventListener('click', () => void api.openPanel());
  $('btn-sidebar-reload').addEventListener('click', () => void api.reloadPanel());
  $('btn-launcher-wizard').addEventListener('click', () => void handleViewNav('wizard'));

  const doStart = async () => {
    const res = await api.startLocalStack();
    if (!res.ok && res.error) {
      state.status = await api.getRuntimeStatus();
      renderStatus();
    }
  };
  const doStop = async () => {
    await api.stopLocalStack();
    state.status = await api.getRuntimeStatus();
    renderStatus();
  };
  const doSync = async () => {
    const res = await api.syncRepository();
    if (res.output) {
      appendLogTo($('log-viewer'), {
        timestamp: new Date().toISOString(),
        source: 'git',
        level: res.ok ? 'info' : 'warn',
        message: res.output,
      });
    }
    void refreshCompat();
  };

  $('btn-sidebar-start').addEventListener('click', () => void doStart());
  $('btn-launcher-start').addEventListener('click', () => void doStart());
  $('btn-sidebar-stop').addEventListener('click', () => void doStop());
  $('btn-launcher-stop').addEventListener('click', () => void doStop());
  $('btn-sidebar-sync').addEventListener('click', () => void doSync());
  $('btn-launcher-sync').addEventListener('click', () => void doSync());

  const openLogs = () => void api.openLogsFolder();
  $('btn-sidebar-logs').addEventListener('click', openLogs);
  $('btn-open-logs-folder').addEventListener('click', openLogs);
  $('btn-setting-logs').addEventListener('click', openLogs);

  $('btn-sidebar-update').addEventListener('click', async () => {
    state.updater = await api.checkForUpdates();
    renderUpdater();
  });

  $('btn-banner-update-action').addEventListener('click', async () => {
    const u = state.updater;
    if (!u) return;
    if (u.status === 'downloaded' && u.canAutoInstall) {
      await api.installShellUpdate();
    } else if (u.canAutoInstall) {
      await api.downloadShellUpdate();
    } else {
      await api.openReleasesPage(u.releaseUrl);
    }
  });

  $('btn-compat-releases').addEventListener('click', () => void api.openReleasesPage());
  $('btn-setting-releases').addEventListener('click', () => void api.openReleasesPage());
  $('btn-setting-check-update').addEventListener('click', async () => {
    state.updater = await api.checkForUpdates();
    renderUpdater();
  });

  // Wizard actions
  $('btn-recheck-deps').addEventListener('click', () => void checkDeps());
  $('btn-wizard-choose-dir').addEventListener('click', async () => {
    const chosen = await api.chooseRepoFolder();
    if (chosen) {
      $('wizard-target-dir').value = chosen;
      state.config = await api.getConfig();
      renderConfig();
    }
  });
  $('btn-wizard-start').addEventListener('click', async () => {
    const customDir = $('wizard-target-dir').value.trim();
    const res = await api.startWorkspaceSetup(customDir || undefined);
    renderSetupProgress(res);
    state.config = await api.getConfig();
    renderConfig();
    state.status = await api.getRuntimeStatus();
    renderStatus();
  });
  $('btn-wizard-cancel').addEventListener('click', () => void api.cancelWorkspaceSetup());

  // Settings actions
  $('btn-setting-browse').addEventListener('click', async () => {
    const chosen = await api.chooseRepoFolder();
    if (chosen) {
      $('setting-repo-path').value = chosen;
      state.config = await api.getConfig();
      renderConfig();
    }
  });
  $('btn-settings-save').addEventListener('click', async () => {
    const patch = {
      repoPath: $('setting-repo-path').value.trim(),
      repoBranch: $('setting-repo-branch').value.trim() || 'main',
      autoStartLocalStack: $('setting-autostart').checked,
      autoCheckUpdates: $('setting-autocheck').checked,
      updateChannel: $('setting-channel').value,
    };
    state.config = await api.updateConfig(patch);
    renderConfig();
    const note = $('settings-saved-note');
    note.hidden = false;
    setTimeout(() => {
      note.hidden = true;
    }, 2200);
    void refreshCompat();
  });

  // Push event subscriptions
  api.onRuntimeLog((entry) => {
    appendLogTo($('log-viewer'), entry);
    if (entry.source === 'setup') {
      appendLogTo($('wizard-log-viewer'), entry);
    }
  });
  api.onRuntimeStatus((st) => {
    state.status = st;
    renderStatus();
  });
  api.onUpdaterChanged((u) => {
    state.updater = u;
    renderUpdater();
  });
  api.onSetupProgress((p) => {
    renderSetupProgress(p);
  });
  api.onLayoutChanged((layout) => {
    state.layout = layout;
    renderLayout();
  });
  api.onNavigateView((view) => {
    if (view === 'wizard') void checkDeps();
    if (view === 'settings') void refreshCompat();
  });

  // Bootstrap initial state
  async function init() {
    const [cfg, status, logs, updaterState, compat] = await Promise.all([
      api.getConfig(),
      api.getRuntimeStatus(),
      api.getRuntimeLogs(),
      api.getUpdaterState(),
      api.checkCompat(),
    ]);
    state.config = cfg;
    state.status = status;
    state.updater = updaterState;
    state.compat = compat;

    renderConfig();
    renderStatus();
    renderUpdater();
    renderCompat();
    renderLayout();

    const logViewer = $('log-viewer');
    for (const entry of logs) {
      appendLogTo(logViewer, entry);
    }
  }

  void init();
})();
