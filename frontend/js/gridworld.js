/**
 * GridWorld Canvas Renderer
 * Problem 55 | Unit 5 | Bootstrapping vs Monte Carlo Targets
 * Register No: RA2311026010088
 */

class GridWorldRenderer {
  constructor(canvasId, options = {}) {
    this.canvas = document.getElementById(canvasId);
    if (!this.canvas) {
      console.error(`Canvas ${canvasId} not found`);
      return;
    }
    this.ctx = this.canvas.getContext('2d');
    this.gridSize = 5;
    this.startState = [0, 0];
    this.goalState = [4, 4];
    this.obstacles = [[1, 1], [1, 3], [2, 2], [3, 1], [3, 3]];

    // Styling configuration
    this.themeColor = options.themeColor || '#00d4aa';
    this.algoName = options.algoName || 'Algorithm';
    this.showHeatmap = false;
    this.showPolicy = false;
    this.showPath = true;

    // Runtime state
    this.path = [];
    this.currentStepIndex = -1;
    this.valueFunction = null;
    this.policyGrid = null;
    this.selectedCell = null;
    this.onCellClick = options.onCellClick || null;

    this.initCanvas();
    this.bindEvents();
    this.render();
  }

  initCanvas() {
    // Handle High-DPI screens
    const rect = this.canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    const displayWidth = rect.width || 420;
    const displayHeight = rect.height || 420;

    this.canvas.width = displayWidth * dpr;
    this.canvas.height = displayHeight * dpr;
    this.ctx.scale(dpr, dpr);
    this.width = displayWidth;
    this.height = displayHeight;
    this.cellSize = this.width / this.gridSize;
  }

  bindEvents() {
    this.canvas.addEventListener('click', (e) => {
      const rect = this.canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const col = Math.floor(x / (rect.width / this.gridSize));
      const row = Math.floor(y / (rect.height / this.gridSize));

      if (row >= 0 && row < this.gridSize && col >= 0 && col < this.gridSize) {
        this.selectedCell = [row, col];
        this.render();
        if (this.onCellClick) {
          this.onCellClick(row, col);
        }
      }
    });

    window.addEventListener('resize', () => {
      this.initCanvas();
      this.render();
    });
  }

  setData({ path, valueFunction, policyGrid }) {
    if (path) this.path = path;
    if (valueFunction) this.valueFunction = valueFunction;
    if (policyGrid) this.policyGrid = policyGrid;
    this.render();
  }

  setStepIndex(index) {
    this.currentStepIndex = index;
    this.render();
  }

  toggleOverlay(mode) {
    if (mode === 'heatmap') {
      this.showHeatmap = !this.showHeatmap;
    } else if (mode === 'policy') {
      this.showPolicy = !this.showPolicy;
    } else if (mode === 'path') {
      this.showPath = !this.showPath;
    }
    this.render();
  }

  isObstacle(r, c) {
    return this.obstacles.some(([or, oc]) => or === r && oc === c);
  }

  isGoal(r, c) {
    return this.goalState[0] === r && this.goalState[1] === c;
  }

  isStart(r, c) {
    return this.startState[0] === r && this.startState[1] === c;
  }

  render() {
    const ctx = this.ctx;
    const w = this.width;
    const h = this.height;
    const cs = this.cellSize;

    ctx.clearRect(0, 0, w, h);

    // Compute min and max value function for heatmap normalization
    let minV = -10, maxV = 10;
    if (this.valueFunction) {
      const validVals = [];
      for (let r = 0; r < this.gridSize; r++) {
        for (let c = 0; c < this.gridSize; c++) {
          if (!this.isObstacle(r, c)) {
            validVals.push(this.valueFunction[r][c]);
          }
        }
      }
      if (validVals.length > 0) {
        minV = Math.min(...validVals);
        maxV = Math.max(...validVals);
        if (maxV === minV) maxV = minV + 1;
      }
    }

    // 1. Draw Grid Cells
    for (let r = 0; r < this.gridSize; r++) {
      for (let c = 0; c < this.gridSize; c++) {
        const x = c * cs;
        const y = r * cs;

        // Base cell styling
        if (this.isObstacle(r, c)) {
          this.drawObstacleCell(x, y, cs);
        } else if (this.isGoal(r, c)) {
          this.drawGoalCell(x, y, cs);
        } else if (this.isStart(r, c)) {
          this.drawStartCell(x, y, cs);
        } else {
          // Normal cell
          if (this.showHeatmap && this.valueFunction) {
            const val = this.valueFunction[r][c];
            const norm = Math.max(0, Math.min(1, (val - minV) / (maxV - minV)));
            ctx.fillStyle = this.getHeatmapColor(norm);
          } else {
            ctx.fillStyle = '#0f172a';
          }
          ctx.fillRect(x + 1, y + 1, cs - 2, cs - 2);
        }

        // Cell border
        ctx.strokeStyle = '#1e293b';
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, cs - 1, cs - 1);

        // Heatmap numeric label
        if (this.showHeatmap && this.valueFunction && !this.isObstacle(r, c)) {
          const val = this.valueFunction[r][c];
          ctx.fillStyle = '#f1f5f9';
          ctx.font = `600 ${Math.floor(cs * 0.18)}px "JetBrains Mono", monospace`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText(val.toFixed(1), x + cs / 2, y + cs / 2);
        }

        // Policy Arrow
        if (this.showPolicy && this.policyGrid && !this.isObstacle(r, c) && !this.isGoal(r, c)) {
          const arrow = this.policyGrid[r][c];
          ctx.fillStyle = this.themeColor;
          ctx.font = `bold ${Math.floor(cs * 0.35)}px sans-serif`;
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          const offsetY = this.showHeatmap ? -cs * 0.16 : 0;
          ctx.fillText(arrow, x + cs / 2, y + cs / 2 + offsetY);
        }

        // Selected Cell Highlight
        if (this.selectedCell && this.selectedCell[0] === r && this.selectedCell[1] === c) {
          ctx.strokeStyle = '#38bdf8';
          ctx.lineWidth = 3;
          ctx.strokeRect(x + 2, y + 2, cs - 4, cs - 4);
        }
      }
    }

    // 2. Draw Optimal Path Trail
    if (this.showPath && this.path && this.path.length > 1) {
      this.drawPathTrail(cs);
    }

    // 3. Draw Active Agent Avatar
    if (this.path && this.path.length > 0 && this.currentStepIndex >= 0) {
      const stepIdx = Math.min(this.currentStepIndex, this.path.length - 1);
      const curr = this.path[stepIdx];
      if (curr && curr.state) {
        this.drawAgentAvatar(curr.state[0], curr.state[1], cs);
      }
    }
  }

  drawObstacleCell(x, y, cs) {
    const ctx = this.ctx;
    ctx.fillStyle = '#1c1917';
    ctx.fillRect(x + 1, y + 1, cs - 2, cs - 2);

    // Hazard Stripes
    ctx.save();
    ctx.beginPath();
    ctx.rect(x + 1, y + 1, cs - 2, cs - 2);
    ctx.clip();
    ctx.strokeStyle = 'rgba(239, 68, 68, 0.25)';
    ctx.lineWidth = 4;
    for (let offset = -cs; offset < cs * 2; offset += 12) {
      ctx.beginPath();
      ctx.moveTo(x + offset, y);
      ctx.lineTo(x + offset + cs, y + cs);
      ctx.stroke();
    }
    ctx.restore();

    // Red Obstacle X
    ctx.fillStyle = '#ef4444';
    ctx.font = `bold ${Math.floor(cs * 0.35)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('✕', x + cs / 2, y + cs / 2);

    ctx.font = `600 ${Math.floor(cs * 0.14)}px "JetBrains Mono", monospace`;
    ctx.fillStyle = 'rgba(239, 68, 68, 0.7)';
    ctx.fillText('-5', x + cs / 2, y + cs * 0.82);
  }

  drawStartCell(x, y, cs) {
    const ctx = this.ctx;
    ctx.fillStyle = '#1e3a8a';
    ctx.fillRect(x + 1, y + 1, cs - 2, cs - 2);

    ctx.fillStyle = '#60a5fa';
    ctx.font = `bold ${Math.floor(cs * 0.3)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('S', x + cs / 2, y + cs * 0.42);

    ctx.font = `700 ${Math.floor(cs * 0.14)}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#93c5fd';
    ctx.fillText('START', x + cs / 2, y + cs * 0.78);
  }

  drawGoalCell(x, y, cs) {
    const ctx = this.ctx;
    ctx.fillStyle = '#78350f';
    ctx.fillRect(x + 1, y + 1, cs - 2, cs - 2);

    ctx.fillStyle = '#fbbf24';
    ctx.font = `bold ${Math.floor(cs * 0.32)}px sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('★', x + cs / 2, y + cs * 0.4);

    ctx.font = `700 ${Math.floor(cs * 0.14)}px "JetBrains Mono", monospace`;
    ctx.fillStyle = '#fef08a';
    ctx.fillText('+10 GOAL', x + cs / 2, y + cs * 0.78);
  }

  drawPathTrail(cs) {
    const ctx = this.ctx;
    const maxIdx = this.currentStepIndex >= 0 ? this.currentStepIndex : this.path.length - 1;
    const limit = Math.min(maxIdx, this.path.length - 1);

    if (limit <= 0) return;

    // Outer glow trail
    ctx.save();
    ctx.beginPath();
    for (let i = 0; i <= limit; i++) {
      const [r, c] = this.path[i].state;
      const px = c * cs + cs / 2;
      const py = r * cs + cs / 2;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = this.themeColor;
    ctx.lineWidth = 3.5;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.shadowColor = this.themeColor;
    ctx.shadowBlur = 10;
    ctx.stroke();
    ctx.restore();

    // Draw waypoint dots with step numbers
    for (let i = 0; i <= limit; i++) {
      const [r, c] = this.path[i].state;
      const px = c * cs + cs / 2;
      const py = r * cs + cs / 2;

      ctx.beginPath();
      ctx.arc(px, py, cs * 0.12, 0, Math.PI * 2);
      ctx.fillStyle = '#0f172a';
      ctx.fill();
      ctx.strokeStyle = this.themeColor;
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = '#ffffff';
      ctx.font = `bold ${Math.floor(cs * 0.13)}px "JetBrains Mono", monospace`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText(i.toString(), px, py);
    }
  }

  drawAgentAvatar(r, c, cs) {
    const ctx = this.ctx;
    const px = c * cs + cs / 2;
    const py = r * cs + cs / 2;

    // Outer pulsing ring
    ctx.save();
    ctx.beginPath();
    ctx.arc(px, py, cs * 0.26, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.shadowColor = '#ffffff';
    ctx.shadowBlur = 12;
    ctx.fill();

    // Inner agent orb
    ctx.beginPath();
    ctx.arc(px, py, cs * 0.18, 0, Math.PI * 2);
    ctx.fillStyle = this.themeColor;
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.stroke();
    ctx.restore();
  }

  getHeatmapColor(t) {
    // Gradient: Deep Purple (0) -> Cyan -> Green -> Gold (1)
    const colors = [
      { r: 24, g: 24, b: 64 },   // dark blue/purple
      { r: 14, g: 116, b: 144 }, // teal/cyan
      { r: 16, g: 185, b: 129 }, // emerald
      { r: 245, g: 158, b: 11 }  // amber gold
    ];
    const n = colors.length - 1;
    const idx = Math.min(Math.floor(t * n), n - 1);
    const frac = (t - idx / n) * n;

    const c1 = colors[idx];
    const c2 = colors[idx + 1];

    const r = Math.round(c1.r + (c2.r - c1.r) * frac);
    const g = Math.round(c1.g + (c2.g - c1.g) * frac);
    const b = Math.round(c1.b + (c2.b - c1.b) * frac);

    return `rgba(${r}, ${g}, ${b}, 0.55)`;
  }
}
