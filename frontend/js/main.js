/**
 * Main Application Controller
 * Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
 * Register No: RA2311026010088
 */

class RLApp {
  constructor() {
    this.apiBase = '';
    this.currentData = null;
    this.isTraining = false;

    // Playback state
    this.isPlaying = false;
    this.playbackStep = 0;
    this.playbackTimer = null;
    this.playbackSpeedMs = 400;

    // Component instances
    this.mcRenderer = null;
    this.tdRenderer = null;
    this.chartManager = null;

    this.init();
  }

  init() {
    this.initRenderers();
    this.chartManager = new RLChartManager();
    this.bindDOMEvents();
    this.bindSliders();
    this.bindOverlays();
    this.bindPlaybackControls();

    // Auto-run initial baseline training
    setTimeout(() => {
      this.triggerTraining();
    }, 300);
  }

  initRenderers() {
    this.mcRenderer = new GridWorldRenderer('mc-grid-canvas', {
      themeColor: '#00d4aa',
      algoName: 'Monte Carlo',
      onCellClick: (r, c) => this.inspectCell(r, c)
    });

    this.tdRenderer = new GridWorldRenderer('td-grid-canvas', {
      themeColor: '#f97316',
      algoName: 'TD Bootstrapping',
      onCellClick: (r, c) => this.inspectCell(r, c)
    });
  }

  bindDOMEvents() {
    // Tab Switching
    const tabBtns = document.querySelectorAll('.tab-btn');
    tabBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        const targetTab = btn.getAttribute('data-tab');
        this.switchTab(targetTab);
      });
    });

    // Algorithm Segmented Control
    const algoBtns = document.querySelectorAll('.segmented-btn');
    algoBtns.forEach(btn => {
      btn.addEventListener('click', () => {
        algoBtns.forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      });
    });

    // Train Button
    const trainBtn = document.getElementById('btn-train');
    if (trainBtn) {
      trainBtn.addEventListener('click', () => this.triggerTraining());
    }
  }

  bindSliders() {
    const bindSlider = (sliderId, valId, format = val => val) => {
      const slider = document.getElementById(sliderId);
      const valDisplay = document.getElementById(valId);
      if (slider && valDisplay) {
        slider.addEventListener('input', (e) => {
          valDisplay.textContent = format(e.target.value);
        });
      }
    };

    bindSlider('slider-episodes', 'val-episodes');
    bindSlider('slider-alpha', 'val-alpha', v => parseFloat(v).toFixed(2));
    bindSlider('slider-gamma', 'val-gamma', v => parseFloat(v).toFixed(2));
    bindSlider('slider-epsilon', 'val-epsilon', v => parseFloat(v).toFixed(2));
  }

  bindOverlays() {
    // MC Overlays
    const setupToggles = (prefix, renderer) => {
      const btnHeatmap = document.getElementById(`${prefix}-toggle-heatmap`);
      const btnPolicy = document.getElementById(`${prefix}-toggle-policy`);
      const btnPath = document.getElementById(`${prefix}-toggle-path`);

      if (btnHeatmap) {
        btnHeatmap.addEventListener('click', () => {
          btnHeatmap.classList.toggle('active');
          renderer.toggleOverlay('heatmap');
        });
      }
      if (btnPolicy) {
        btnPolicy.addEventListener('click', () => {
          btnPolicy.classList.toggle('active');
          renderer.toggleOverlay('policy');
        });
      }
      if (btnPath) {
        btnPath.addEventListener('click', () => {
          btnPath.classList.toggle('active');
          renderer.toggleOverlay('path');
        });
      }
    };

    setupToggles('mc', this.mcRenderer);
    setupToggles('td', this.tdRenderer);
  }

  bindPlaybackControls() {
    const btnPlay = document.getElementById('btn-play-pause');
    const btnStep = document.getElementById('btn-step');
    const btnReset = document.getElementById('btn-reset');
    const speedSlider = document.getElementById('slider-speed');

    if (btnPlay) {
      btnPlay.addEventListener('click', () => this.togglePlayback());
    }

    if (btnStep) {
      btnStep.addEventListener('click', () => this.stepPlayback());
    }

    if (btnReset) {
      btnReset.addEventListener('click', () => this.resetPlayback());
    }

    if (speedSlider) {
      speedSlider.addEventListener('input', (e) => {
        // Speed range: 100ms (fast) to 800ms (slow)
        this.playbackSpeedMs = parseInt(e.target.value, 10);
        if (this.isPlaying) {
          clearInterval(this.playbackTimer);
          this.playbackTimer = setInterval(() => this.stepPlayback(), this.playbackSpeedMs);
        }
      });
    }
  }

  switchTab(tabId) {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-pane').forEach(p => p.classList.remove('active'));

    const activeBtn = document.querySelector(`.tab-btn[data-tab="${tabId}"]`);
    const activePane = document.getElementById(`pane-${tabId}`);

    if (activeBtn) activeBtn.classList.add('active');
    if (activePane) activePane.classList.add('active');

    // Redraw canvases and charts on tab switch to ensure proper sizing
    if (tabId === 'grid' || tabId === 'overview') {
      setTimeout(() => {
        if (this.mcRenderer) {
          this.mcRenderer.initCanvas();
          this.mcRenderer.render();
        }
        if (this.tdRenderer) {
          this.tdRenderer.initCanvas();
          this.tdRenderer.render();
        }
      }, 50);
    }

    if (tabId === 'analysis' && this.currentData) {
      setTimeout(() => {
        this.chartManager.renderAllCharts(this.currentData);
      }, 50);
    }
  }

  async triggerTraining() {
    if (this.isTraining) return;

    this.isTraining = true;
    const trainBtn = document.getElementById('btn-train');
    const progressPanel = document.getElementById('progress-panel');
    const progressBar = document.getElementById('progress-fill');
    const progressStatus = document.getElementById('progress-status');

    if (trainBtn) {
      trainBtn.disabled = true;
      trainBtn.innerHTML = `<span>⚡</span> Training Agents...`;
    }

    if (progressPanel) progressPanel.classList.add('active');
    if (progressBar) progressBar.style.width = '15%';
    if (progressStatus) progressStatus.textContent = 'Simulating episodes...';

    const episodes = parseInt(document.getElementById('slider-episodes').value, 10) || 500;
    const alpha = parseFloat(document.getElementById('slider-alpha').value) || 0.1;
    const gamma = parseFloat(document.getElementById('slider-gamma').value) || 0.95;
    const epsilon = parseFloat(document.getElementById('slider-epsilon').value) || 0.1;

    const activeAlgoBtn = document.querySelector('.segmented-btn.active');
    const algorithm = activeAlgoBtn ? activeAlgoBtn.getAttribute('data-algo') : 'both';

    // Animate progress bar slightly for realism
    let p = 20;
    const interval = setInterval(() => {
      p = Math.min(p + 15, 90);
      if (progressBar) progressBar.style.width = `${p}%`;
    }, 150);

    try {
      const response = await fetch(`${this.apiBase}/api/train`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          episodes,
          algorithm,
          alpha,
          gamma,
          epsilon,
          seed: 42
        })
      });

      clearInterval(interval);
      if (progressBar) progressBar.style.width = '100%';
      if (progressStatus) progressStatus.textContent = 'Completed!';

      const result = await response.json();

      if (result.status === 'success') {
        this.currentData = result;
        this.updateUIWithResults(result);
        this.showToast('Training completed successfully!', 'success');
      } else {
        this.showToast(`Error: ${result.message}`, 'error');
      }
    } catch (err) {
      clearInterval(interval);
      console.error('Training request failed:', err);
      this.showToast('Failed to connect to backend server', 'error');
    } finally {
      this.isTraining = false;
      if (trainBtn) {
        trainBtn.disabled = false;
        trainBtn.innerHTML = `<span>▶</span> Train Agents`;
      }
      setTimeout(() => {
        if (progressPanel) progressPanel.classList.remove('active');
      }, 1000);
    }
  }

  updateUIWithResults(data) {
    const mc = data.mc;
    const td = data.td;
    const summary = data.comparison_summary;

    // Update KPI Banner
    if (summary && summary.mc_metrics && summary.td_metrics) {
      const mcM = summary.mc_metrics;
      const tdM = summary.td_metrics;

      this.setText('kpi-mc-conv', `Ep ${mcM.convergence_episode}`);
      this.setText('kpi-td-conv', `Ep ${tdM.convergence_episode}`);

      this.setText('kpi-mc-var', `${mcM.overall_variance}`);
      this.setText('kpi-td-var', `${tdM.overall_variance}`);

      this.setText('kpi-mc-len', `${mcM.optimal_path_length} steps`);
      this.setText('kpi-td-len', `${tdM.optimal_path_length} steps`);

      this.setText('kpi-mc-rew', `${mcM.final_mean_reward}`);
      this.setText('kpi-td-rew', `${tdM.final_mean_reward}`);

      this.setText('summary-conv-winner', summary.convergence_winner);
      this.setText('summary-var-winner', summary.variance_winner);
      this.setText('summary-var-ratio', `${summary.variance_ratio}x`);
    }

    // Update Renderers
    if (mc && this.mcRenderer) {
      this.mcRenderer.setData({
        path: mc.optimal_path,
        valueFunction: mc.value_function,
        policyGrid: mc.policy_grid
      });
    }

    if (td && this.tdRenderer) {
      this.tdRenderer.setData({
        path: td.optimal_path,
        valueFunction: td.value_function,
        policyGrid: td.policy_grid
      });
    }

    // Reset playback
    this.resetPlayback();

    // Render Charts
    this.chartManager.renderAllCharts(data);

    // Initial cell inspector at start state (0, 0)
    this.inspectCell(0, 0);
  }

  inspectCell(r, c) {
    const coordDisplay = document.getElementById('inspector-cell-coord');
    const typeDisplay = document.getElementById('inspector-cell-type');
    if (coordDisplay) coordDisplay.textContent = `State S(${r}, ${c})`;

    let cellType = 'Normal Cell (Reward: -1)';
    if (r === 0 && c === 0) cellType = 'Start State (0, 0)';
    else if (r === 4 && c === 4) cellType = 'Goal State (Reward: +10)';
    else if (this.isObstacle(r, c)) cellType = 'Obstacle Trap (Reward: -5)';

    if (typeDisplay) typeDisplay.textContent = cellType;

    const stateKey = `${r},${c}`;
    const mcQ = this.currentData?.mc?.q_table?.[stateKey] || { UP: 0, RIGHT: 0, DOWN: 0, LEFT: 0, visits: 0 };
    const tdQ = this.currentData?.td?.q_table?.[stateKey] || { UP: 0, RIGHT: 0, DOWN: 0, LEFT: 0, visits: 0 };

    this.updateInspectorGauges('mc', mcQ);
    this.updateInspectorGauges('td', tdQ);
  }

  updateInspectorGauges(prefix, qData) {
    const actions = ['UP', 'RIGHT', 'DOWN', 'LEFT'];
    const maxVal = Math.max(...actions.map(a => Math.abs(qData[a] || 0)), 1);

    actions.forEach(a => {
      const val = qData[a] || 0;
      const valElem = document.getElementById(`inspect-${prefix}-val-${a.toLowerCase()}`);
      const barElem = document.getElementById(`inspect-${prefix}-bar-${a.toLowerCase()}`);

      if (valElem) valElem.textContent = val.toFixed(2);
      if (barElem) {
        const pct = Math.min(100, Math.max(5, (Math.abs(val) / maxVal) * 100));
        barElem.style.width = `${pct}%`;
        if (val < 0) {
          barElem.style.background = '#ef4444';
        } else {
          barElem.style.background = prefix === 'mc' ? '#00d4aa' : '#f97316';
        }
      }
    });

    const visitsElem = document.getElementById(`inspect-${prefix}-visits`);
    if (visitsElem) visitsElem.textContent = `${qData.visits || 0} visits`;
  }

  isObstacle(r, c) {
    const obs = [[1, 1], [1, 3], [2, 2], [3, 1], [3, 3]];
    return obs.some(([or, oc]) => or === r && oc === c);
  }

  // Playback Animation Methods
  togglePlayback() {
    if (this.isPlaying) {
      this.pausePlayback();
    } else {
      this.startPlayback();
    }
  }

  startPlayback() {
    this.isPlaying = true;
    const btn = document.getElementById('btn-play-pause');
    if (btn) btn.innerHTML = '⏸';

    this.playbackTimer = setInterval(() => {
      this.stepPlayback();
    }, this.playbackSpeedMs);
  }

  pausePlayback() {
    this.isPlaying = false;
    const btn = document.getElementById('btn-play-pause');
    if (btn) btn.innerHTML = '▶';
    if (this.playbackTimer) {
      clearInterval(this.playbackTimer);
      this.playbackTimer = null;
    }
  }

  stepPlayback() {
    const mcPath = this.currentData?.mc?.optimal_path || [];
    const tdPath = this.currentData?.td?.optimal_path || [];
    const maxLen = Math.max(mcPath.length, tdPath.length);

    if (maxLen === 0) return;

    this.playbackStep++;
    if (this.playbackStep >= maxLen) {
      this.playbackStep = maxLen - 1;
      this.pausePlayback();
    }

    this.updatePlaybackUI();
  }

  resetPlayback() {
    this.pausePlayback();
    this.playbackStep = 0;
    this.updatePlaybackUI();
  }

  updatePlaybackUI() {
    const stepLabel = document.getElementById('playback-step-label');
    if (stepLabel) stepLabel.textContent = `Step: ${this.playbackStep}`;

    if (this.mcRenderer) this.mcRenderer.setStepIndex(this.playbackStep);
    if (this.tdRenderer) this.tdRenderer.setStepIndex(this.playbackStep);
  }

  setText(id, text) {
    const elem = document.getElementById(id);
    if (elem) elem.textContent = text;
  }

  showToast(message, type = 'info') {
    const container = document.getElementById('toast-container');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    const icon = type === 'success' ? '✓' : type === 'error' ? '✕' : 'ℹ';
    toast.innerHTML = `<span style="font-weight:bold">${icon}</span><span>${message}</span>`;
    container.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateX(100%)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }
}

// Instantiate on DOM load
document.addEventListener('DOMContentLoaded', () => {
  window.rlApp = new RLApp();
});
