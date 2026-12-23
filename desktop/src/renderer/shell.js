(() => {
  const api = window.dronelabDesktop;
  if (!api) {
    const errEl = document.getElementById('banner-failure');
    const msgEl = document.getElementById('banner-failure-msg');
    if (errEl && msgEl) {
      errEl.hidden = false;
      msgEl.textContent = 'Desktop IPC bridge failed to load. Please restart DroneLab.';
    }
    return;
  }

  const state = {
    config: null,
    status: null,
    updater: null,
    compat: null,
    layout: {
      viewMode: 'launcher',
      sidebarCollapsed: false,
      sidebarWidth: 0,
      panelLoaded: false,
      panelFailureReason: null,
    },
    setupProgress: null,
  };

  const $ = (id) => document.getElementById(id);
  const on = (id, event, handler) => {
    const el = $(id);
    if (el) el.addEventListener(event, handler);
  };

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
    const mode = state.layout.viewMode || 'launcher';
    const compactToolbar = Boolean(state.layout.sidebarCollapsed) && mode === 'panel';
    if (appEl) {
      appEl.classList.toggle('toolbar-compact', compactToolbar);
    }

    document.querySelectorAll('.seg-item').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.view === mode);
      btn.setAttribute('aria-pressed', btn.dataset.view === mode ? 'true' : 'false');
    });

    ['panel', 'launcher', 'wizard', 'settings'].forEach((v) => {
      const el = $(`view-${v}`);
      if (el) el.hidden = mode !== v;
    });

    const failureBanner = $('banner-failure');
    if (failureBanner) {
      if (state.layout.panelFailureReason && mode !== 'panel') {
        failureBanner.hidden = false;
        $('banner-failure-msg').textContent = state.layout.panelFailureReason;
      } else {
        failureBanner.hidden = true;
      }
    }
  }

  function renderConfig() {
    const cfg = state.config;
    if (!cfg) return;

    const select = $('profile-select');
    if (select) {
      select.innerHTML = '';
      for (const p of cfg.profiles || []) {
        const opt = document.createElement('option');
        opt.value = p.id;
        opt.textContent = p.name;
        if (p.id === cfg.activeProfileId) opt.selected = true;
        select.appendChild(opt);
      }
    }

    const active =
      (cfg.profiles || []).find((p) => p.id === cfg.activeProfileId) || (cfg.profiles || [])[0];
    if (active) {
      if ($('launcher-profile-name')) $('launcher-profile-name').textContent = active.name;
      if ($('launcher-profile-desc')) $('launcher-profile-desc').textContent = active.description || '';
      if ($('launcher-profile-pill')) $('launcher-profile-pill').textContent = active.mode;
    }

    if ($('launcher-repo-path')) $('launcher-repo-path').textContent = cfg.repoPath || 'Not configured';
    if ($('setting-repo-path')) $('setting-repo-path').value = cfg.repoPath || '';
    if ($('setting-repo-branch')) $('setting-repo-branch').value = cfg.repoBranch || 'main';
    if ($('setting-autostart')) $('setting-autostart').checked = Boolean(cfg.autoStartLocalStack);
    if ($('setting-autocheck')) $('setting-autocheck').checked = cfg.autoCheckUpdates !== false;
    if ($('setting-channel')) $('setting-channel').value = cfg.updateChannel || 'stable';
  }

  function renderStatus() {
    const st = state.status;
    if (!st) return;

    const uiDot = $('dot-ui');
    const apiDot = $('dot-api');
    if (uiDot) uiDot.className = `dot ${st.uiReachable ? 'online' : 'offline'}`;
    if (apiDot) apiDot.className = `dot ${st.apiReachable ? 'online' : 'offline'}`;

    if ($('text-ui')) {
      $('text-ui').textContent = st.uiReachable
        ? `UI ${st.uiLatencyMs != null ? `${st.uiLatencyMs}ms` : 'OK'}`
        : 'UI —';
    }
    if ($('text-api')) {
      $('text-api').textContent = st.apiReachable
        ? `API ${st.apiLatencyMs != null ? `${st.apiLatencyMs}ms` : 'OK'}`
        : 'API —';
    }

    const verLabel = [st.backendVersion, st.backendCommit ? st.backendCommit.slice(0, 7) : null]
      .filter(Boolean)
      .join(' · ');
    if ($('launcher-backend-ver')) {
      $('launcher-backend-ver').textContent = verLabel || '—';
    }

    if ($('panel-loading-url')) $('panel-loading-url').textContent = st.uiUrl;
    if ($('launcher-ui-url')) $('launcher-ui-url').textContent = st.uiUrl;
    if ($('launcher-health-url')) $('launcher-health-url').textContent = st.healthUrl;
    if ($('launcher-checked-at')) $('launcher-checked-at').textContent = `Synced ${formatTime(st.checkedAt)}`;

    const metricUi = $('metric-ui');
    if (metricUi) {
      metricUi.textContent = st.uiReachable ? 'Online' : 'Offline';
      metricUi.className = `metric-value ${st.uiReachable ? 'online' : 'offline'}`;
    }
    if ($('metric-ui-latency')) {
      $('metric-ui-latency').textContent = st.uiLatencyMs != null ? `${st.uiLatencyMs} ms` : 'Unreachable';
    }

    const metricApi = $('metric-api');
    if (metricApi) {
      metricApi.textContent = st.apiReachable ? 'Online' : 'Offline';
      metricApi.className = `metric-value ${st.apiReachable ? 'online' : 'offline'}`;
    }
    if ($('metric-api-latency')) {
      $('metric-api-latency').textContent = st.apiLatencyMs != null ? `${st.apiLatencyMs} ms` : 'Unreachable';
    }

    if ($('launcher-ownership')) {
      $('launcher-ownership').textContent =
        st.mode === 'cloud'
          ? 'Hosted Cloud'
          : st.managed
          ? 'Managed by DroneLab Desktop'
          : st.uiReachable || st.apiReachable
          ? 'External local process (./start.sh)'
          : 'Stopped';
    }

    if ($('launcher-last-error')) $('launcher-last-error').textContent = st.lastError || 'None';

    const isCloud = st.mode === 'cloud';
    const isAttach = st.mode === 'attach';
    if ($('btn-launcher-start')) $('btn-launcher-start').disabled = isCloud || isAttach;
    if ($('btn-launcher-stop')) $('btn-launcher-stop').disabled = !st.managed;
    if ($('btn-launcher-sync')) $('btn-launcher-sync').disabled = isCloud;

    const repoWarn = $('launcher-repo-warning');
    if (repoWarn) {
      if (st.mode === 'managed' && !st.repoValid && st.repoValidationReason) {
        repoWarn.hidden = false;
        repoWarn.textContent = st.repoValidationReason;
      } else {
        repoWarn.hidden = true;
      }
    }
  }

  function renderUpdater() {
    const u = state.updater;
    if (!u) return;

    if ($('shell-version-badge')) $('shell-version-badge').textContent = `v${u.shellVersion}`;
    if ($('setting-shell-ver')) $('setting-shell-ver').textContent = u.shellVersion;
    if ($('setting-update-status')) {
      $('setting-update-status').textContent = u.availableVersion
        ? `${u.status} (v${u.availableVersion})`
        : u.status;
    }
    if ($('setting-auto-install')) {
      $('setting-auto-install').textContent = u.canAutoInstall
        ? 'Yes (Developer ID signed)'
        : 'Manual DMG download (unsigned build)';
    }
    if ($('setting-upstream-commit')) {
      $('setting-upstream-commit').textContent = u.remoteRepoCommit
        ? `${u.remoteRepoCommit.sha} — ${u.remoteRepoCommit.message}`
        : 'Offline / unchecked';
    }

    const dot = $('dot-update');
    const pill = $('text-update-pill');
    const banner = $('banner-update');
    if (!banner) return;

    if (u.status === 'available' || u.status === 'downloaded') {
      if (dot) dot.className = 'dot warn';
      if (pill) pill.textContent = `v${u.availableVersion} available`;
      banner.hidden = false;
      $('banner-update-title').textContent =
        u.status === 'downloaded'
          ? `DroneLab v${u.availableVersion} ready to install`
          : `DroneLab v${u.availableVersion} available`;
      $('banner-update-msg').textContent = u.canAutoInstall
        ? 'Download and install the updated desktop shell.'
        : 'Unsigned macOS build: open GitHub Releases to download the latest DMG.';
      $('btn-banner-update-action').textContent =
        u.status === 'downloaded' ? 'Restart & Install' : u.canAutoInstall ? 'Download' : 'Open Releases';
    } else if (u.status === 'downloading') {
      if (dot) dot.className = 'dot neutral';
      if (pill) pill.textContent = `Downloading ${u.progressPercent ?? 0}%`;
      banner.hidden = false;
      $('banner-update-title').textContent = 'Downloading update…';
      $('banner-update-msg').textContent = `Progress: ${u.progressPercent ?? 0}%`;
      $('btn-banner-update-action').textContent = 'Downloading…';
    } else if (u.status === 'checking') {
      if (dot) dot.className = 'dot neutral';
      if (pill) pill.textContent = 'Checking…';
      banner.hidden = true;
    } else {
      if (dot) dot.className = 'dot online';
      if (pill) pill.textContent = 'Up to date';
      banner.hidden = true;
    }
  }

  function renderCompat() {
    const c = state.compat;
    if (!c) return;
    if ($('setting-compat-status')) {
      $('setting-compat-status').textContent = `${c.status} (min v${c.minShellVersion}, rec v${c.recommendedShellVersion})`;
    }
    const banner = $('banner-compat');
    if (!banner) return;
    if (c.status === 'compatible') {
      banner.hidden = true;
    } else {
      banner.hidden = false;
      banner.className = `notice ${c.status === 'upgrade-required' ? 'danger' : 'warn'}`;
      $('banner-compat-title').textContent =
        c.status === 'upgrade-required'
          ? 'Desktop shell upgrade required'
          : 'Desktop shell upgrade recommended';
      $('banner-compat-msg').textContent = c.message || '';
    }
  }

  function renderDependencies(result) {
    const list = $('deps-list');
    if (!list) return;
    list.innerHTML = '';
    const pill = $('deps-summary-pill');
    if (pill) {
      pill.textContent = result.allOk ? 'All ready' : 'Action needed';
      pill.className = `mode-tag ${result.allOk ? 'ok' : 'warn'}`;
    }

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
        `<span class="mode-tag ${ok ? 'ok' : 'danger'}">${escapeHtml(statusText)}</span></div>` +
        `<div class="mono-muted">${escapeHtml(item.hint)}</div>`;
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
    if (pill) {
      pill.textContent = progress.running
        ? 'Running…'
        : progress.completed
        ? 'Completed'
        : progress.error
        ? 'Failed'
        : 'Idle';
      pill.className = `mode-tag ${progress.completed ? 'ok' : progress.error ? 'danger' : ''}`;
    }

    if ($('btn-wizard-start')) $('btn-wizard-start').disabled = progress.running;
    if ($('btn-wizard-cancel')) $('btn-wizard-cancel').disabled = !progress.running;

    const errBox = $('wizard-error');
    if (errBox) {
      if (progress.error) {
        errBox.hidden = false;
        errBox.textContent = progress.error;
      } else {
        errBox.hidden = true;
      }
    }

    for (const [stepId, info] of Object.entries(progress.steps || {})) {
      const row = document.querySelector(`.wizard-step[data-step="${stepId}"]`);
      if (!row) continue;
      const msgEl = row.querySelector('.step-msg');
      if (msgEl) msgEl.textContent = info.message || info.status;
      const badge = row.querySelector('.step-status');
      if (badge) {
        badge.textContent = info.status;
        badge.className = `step-status mode-tag ${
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
  }

  async function refreshCompat() {
    state.compat = await api.checkCompat();
    renderCompat();
  }

  async function checkDeps() {
    if ($('deps-summary-pill')) $('deps-summary-pill').textContent = 'Checking…';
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
    if (view === 'wizard') void checkDeps();
    if (view === 'settings') void refreshCompat();
  }

  // Segmented control navigation
  document.querySelectorAll('.seg-item').forEach((btn) => {
    btn.addEventListener('click', () => void handleViewNav(btn.dataset.view));
  });

  on('btn-toolbar-status', 'click', () => void handleViewNav('launcher'));
  on('btn-toolbar-reload', 'click', () => void api.reloadPanel());
  on('btn-toolbar-logs', 'click', () => void api.openLogsFolder());

  on('profile-select', 'change', async (e) => {
    state.config = await api.switchProfile(e.target.value);
    renderConfig();
    state.status = await api.getRuntimeStatus();
    renderStatus();
    void refreshCompat();
  });

  on('btn-launcher-open', 'click', () => void api.openPanel());
  on('btn-failure-retry', 'click', () => void api.openPanel());
  on('btn-launcher-wizard', 'click', () => void handleViewNav('wizard'));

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

  on('btn-launcher-start', 'click', () => void doStart());
  on('btn-launcher-stop', 'click', () => void doStop());
  on('btn-launcher-sync', 'click', () => void doSync());

  const openLogs = () => void api.openLogsFolder();
  on('btn-open-logs-folder', 'click', openLogs);
  on('btn-setting-logs', 'click', openLogs);

  on('btn-toolbar-update', 'click', async () => {
    state.updater = await api.checkForUpdates();
    renderUpdater();
  });

  on('btn-banner-update-action', 'click', async () => {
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

  on('btn-compat-releases', 'click', () => void api.openReleasesPage());
  on('btn-setting-releases', 'click', () => void api.openReleasesPage());
  on('btn-setting-check-update', 'click', async () => {
    state.updater = await api.checkForUpdates();
    renderUpdater();
  });

  // Wizard actions
  on('btn-recheck-deps', 'click', () => void checkDeps());
  on('btn-wizard-choose-dir', 'click', async () => {
    const chosen = await api.chooseRepoFolder();
    if (chosen) {
      $('wizard-target-dir').value = chosen;
      state.config = await api.getConfig();
      renderConfig();
    }
  });
  on('btn-wizard-start', 'click', async () => {
    const customDir = $('wizard-target-dir').value.trim();
    const res = await api.startWorkspaceSetup(customDir || undefined);
    renderSetupProgress(res);
    state.config = await api.getConfig();
    renderConfig();
    state.status = await api.getRuntimeStatus();
    renderStatus();
  });
  on('btn-wizard-cancel', 'click', () => void api.cancelWorkspaceSetup());

  // Settings actions
  on('btn-setting-browse', 'click', async () => {
    const chosen = await api.chooseRepoFolder();
    if (chosen) {
      $('setting-repo-path').value = chosen;
      state.config = await api.getConfig();
      renderConfig();
    }
  });
  on('btn-settings-save', 'click', async () => {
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
    if (note) {
      note.hidden = false;
      setTimeout(() => {
        note.hidden = true;
      }, 2200);
    }
    void refreshCompat();
  });

  // Push events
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
    // Re-sync profile config in case menu bar switched profile
    void api.getConfig().then((cfg) => {
      state.config = cfg;
      renderConfig();
    });
  });

  async function init() {
    try {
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
    } catch (err) {
      const errEl = $('banner-failure');
      const msgEl = $('banner-failure-msg');
      if (errEl && msgEl) {
        errEl.hidden = false;
        msgEl.textContent = err instanceof Error ? err.message : String(err);
      }
    }
  }

  void init();
})();
