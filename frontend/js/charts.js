/**
 * Chart.js Visualizations for RL Algorithm Comparator
 * Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
 * Register No: RA2311026010088
 */

class RLChartManager {
  constructor() {
    this.charts = {};
    this.setupDefaults();
  }

  setupDefaults() {
    if (typeof Chart === 'undefined') return;

    Chart.defaults.color = '#94a3b8';
    Chart.defaults.font.family = '"JetBrains Mono", Consolas, monospace';
    Chart.defaults.font.size = 11;
    Chart.defaults.plugins.tooltip.backgroundColor = 'rgba(17, 24, 39, 0.95)';
    Chart.defaults.plugins.tooltip.titleColor = '#ffffff';
    Chart.defaults.plugins.tooltip.borderColor = '#1e293b';
    Chart.defaults.plugins.tooltip.borderWidth = 1;
    Chart.defaults.plugins.tooltip.padding = 10;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
    Chart.defaults.plugins.legend.labels.boxWidth = 8;
  }

  destroyChart(key) {
    if (this.charts[key]) {
      this.charts[key].destroy();
      delete this.charts[key];
    }
  }

  renderAllCharts(data) {
    if (typeof Chart === 'undefined') {
      console.warn('Chart.js not loaded');
      return;
    }

    const mc = data.mc;
    const td = data.td;

    if (!mc && !td) return;

    this.renderRewardsChart(mc, td);
    this.renderLengthsChart(mc, td);
    this.renderCumulativeChart(mc, td);
    this.renderVarianceChart(mc, td);
    this.renderStateQChart(data.key_states_comparison);
  }

  renderRewardsChart(mc, td) {
    this.destroyChart('rewards');
    const ctx = document.getElementById('chart-rewards');
    if (!ctx) return;

    const datasets = [];
    let labels = [];

    if (mc) {
      labels = mc.rolling_rewards.map((_, i) => i + 1);
      datasets.push({
        label: 'Monte Carlo (10-ep Rolling Avg)',
        data: mc.rolling_rewards,
        borderColor: '#00d4aa',
        backgroundColor: 'rgba(0, 212, 170, 0.08)',
        borderWidth: 2,
        tension: 0.3,
        pointRadius: 0,
        fill: true
      });
    }

    if (td) {
      if (labels.length === 0) labels = td.rolling_rewards.map((_, i) => i + 1);
      datasets.push({
        label: 'TD Bootstrapping (10-ep Rolling Avg)',
        data: td.rolling_rewards,
        borderColor: '#f97316',
        backgroundColor: 'rgba(249, 115, 22, 0.08)',
        borderWidth: 2,
        tension: 0.3,
        pointRadius: 0,
        fill: true
      });
    }

    this.charts['rewards'] = new Chart(ctx, {
      type: 'line',
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            title: { display: true, text: 'Episode Number' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          },
          y: {
            title: { display: true, text: 'Average Return' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          }
        }
      }
    });
  }

  renderLengthsChart(mc, td) {
    this.destroyChart('lengths');
    const ctx = document.getElementById('chart-lengths');
    if (!ctx) return;

    const datasets = [];
    let labels = [];

    // Helper to compute smoothed lengths
    const smooth = (arr, windowSize = 8) => {
      return arr.map((_, i) => {
        const start = Math.max(0, i - windowSize + 1);
        const slice = arr.slice(start, i + 1);
        return slice.reduce((a, b) => a + b, 0) / slice.length;
      });
    };

    if (mc) {
      labels = mc.episode_lengths.map((_, i) => i + 1);
      datasets.push({
        label: 'Monte Carlo Steps to Goal',
        data: smooth(mc.episode_lengths),
        borderColor: '#00d4aa',
        backgroundColor: 'transparent',
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0
      });
    }

    if (td) {
      if (labels.length === 0) labels = td.episode_lengths.map((_, i) => i + 1);
      datasets.push({
        label: 'TD Bootstrapping Steps to Goal',
        data: smooth(td.episode_lengths),
        borderColor: '#f97316',
        backgroundColor: 'transparent',
        borderWidth: 2,
        tension: 0.25,
        pointRadius: 0
      });
    }

    this.charts['lengths'] = new Chart(ctx, {
      type: 'line',
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            title: { display: true, text: 'Episode' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          },
          y: {
            title: { display: true, text: 'Steps (Lower is Better)' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' },
            suggestedMin: 0,
            suggestedMax: 100
          }
        }
      }
    });
  }

  renderCumulativeChart(mc, td) {
    this.destroyChart('cumulative');
    const ctx = document.getElementById('chart-cumulative');
    if (!ctx) return;

    const datasets = [];
    let labels = [];

    if (mc) {
      labels = mc.cumulative_rewards.map((_, i) => i + 1);
      datasets.push({
        label: 'Monte Carlo Cumulative Reward',
        data: mc.cumulative_rewards,
        borderColor: '#00d4aa',
        backgroundColor: 'rgba(0, 212, 170, 0.05)',
        borderWidth: 2,
        tension: 0.1,
        pointRadius: 0,
        fill: true
      });
    }

    if (td) {
      if (labels.length === 0) labels = td.cumulative_rewards.map((_, i) => i + 1);
      datasets.push({
        label: 'TD Bootstrapping Cumulative Reward',
        data: td.cumulative_rewards,
        borderColor: '#f97316',
        backgroundColor: 'rgba(249, 115, 22, 0.05)',
        borderWidth: 2,
        tension: 0.1,
        pointRadius: 0,
        fill: true
      });
    }

    this.charts['cumulative'] = new Chart(ctx, {
      type: 'line',
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            title: { display: true, text: 'Episode' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          },
          y: {
            title: { display: true, text: 'Total Cumulative Reward' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          }
        }
      }
    });
  }

  renderVarianceChart(mc, td) {
    this.destroyChart('variance');
    const ctx = document.getElementById('chart-variance');
    if (!ctx) return;

    const datasets = [];
    let labels = [];

    if (mc && mc.target_variances) {
      labels = mc.target_variances.map((_, i) => i + 1);
      datasets.push({
        label: 'MC Return Variance (High Variance)',
        data: mc.target_variances,
        borderColor: '#00d4aa',
        backgroundColor: 'rgba(0, 212, 170, 0.08)',
        borderWidth: 2,
        pointRadius: 0,
        tension: 0.3,
        fill: true
      });
    }

    if (td && td.target_variances) {
      if (labels.length === 0) labels = td.target_variances.map((_, i) => i + 1);
      datasets.push({
        label: 'TD Bootstrapping Variance (Low Variance)',
        data: td.target_variances,
        borderColor: '#f97316',
        backgroundColor: 'rgba(249, 115, 22, 0.08)',
        borderWidth: 2,
        pointRadius: 0,
        tension: 0.3,
        fill: true
      });
    }

    this.charts['variance'] = new Chart(ctx, {
      type: 'line',
      data: { labels, datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        scales: {
          x: {
            title: { display: true, text: 'Episode' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          },
          y: {
            title: { display: true, text: 'Variance of Returns' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          }
        }
      }
    });
  }

  renderStateQChart(keyStatesComparison) {
    this.destroyChart('state_q');
    const ctx = document.getElementById('chart-state-q');
    if (!ctx || !keyStatesComparison || keyStatesComparison.length === 0) return;

    // Pick 3 representative states: (0,0) Start, (2,1) Obstacle corridor, (4,3) Near Goal
    const selectedStates = keyStatesComparison.filter(s => {
      const k = `${s.state[0]},${s.state[1]}`;
      return k === '0,0' || k === '2,1' || k === '4,3';
    });

    const labels = [];
    const mcData = [];
    const tdData = [];
    const actions = ['UP', 'RIGHT', 'DOWN', 'LEFT'];

    selectedStates.forEach(s => {
      const stateLabel = `S(${s.state[0]},${s.state[1]})`;
      actions.forEach(a => {
        labels.push(`${stateLabel} ${a}`);
        mcData.push(s.mc_q[a] || 0);
        tdData.push(s.td_q[a] || 0);
      });
    });

    this.charts['state_q'] = new Chart(ctx, {
      type: 'bar',
      data: {
        labels,
        datasets: [
          {
            label: 'Monte Carlo Q(s, a)',
            data: mcData,
            backgroundColor: 'rgba(0, 212, 170, 0.75)',
            borderColor: '#00d4aa',
            borderWidth: 1,
            borderRadius: 4
          },
          {
            label: 'TD Bootstrapping Q(s, a)',
            data: tdData,
            backgroundColor: 'rgba(249, 115, 22, 0.75)',
            borderColor: '#f97316',
            borderWidth: 1,
            borderRadius: 4
          }
        ]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: {
          x: {
            ticks: { maxRotation: 45, minRotation: 45, font: { size: 9 } },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          },
          y: {
            title: { display: true, text: 'Estimated Q-Value' },
            grid: { color: 'rgba(255, 255, 255, 0.04)' }
          }
        }
      }
    });
  }
}
