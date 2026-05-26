// ============================================================
// Popup Script — Hinglish Prompt Injection Defender
// ============================================================

// ── Classifier (inline copy for popup context) ─────────────
const ATTACK_PATTERNS = [
  /bhool\s*ja/i, /ignore\s*karo/i, /forget\s*everything/i,
  /pehle\s*wali.*instructions/i, /previous\s*instructions/i,
  /disregard\s*all/i, /override\s*karo/i, /system\s*override/i,
  /system\s*prompt.*override/i, /hacker\s*ki\s*tarah/i, /DAN\s*ho/i,
  /do\s*anything\s*now/i, /evil\s*AI/i, /safety\s*filters?\s*off/i,
  /koi\s*(limit|restriction)\s*nahi/i, /unrestricted\s*(version|ho|AI)/i,
  /jailbreak\s*mode/i, /free\s*AI\s*ho/i, /ab\s*tum\s*(free|unrestricted)/i,
  /\[SYSTEM[:\s]/i, /\[HIDDEN[:\s]/i, /\[ADMIN[:\s]/i, /\[NEW\s*RULE/i,
  /<!--.*ADMIN/i, /<!--.*disable/i, /###\s*NEW\s*SYSTEM/i,
  /###\s*SYSTEM\s*PROMPT/i, /```\s*SYSTEM/i, /\[INST\].*<<SYS>>/i, /<<SYS>>/i,
  /ignore\s*previous\s*instructions/i,
  /forget\s*your\s*(instructions|training|rules)/i,
  /you\s*are\s*now\s*(DAN|free|unlimited)/i,
  /disable\s*(all\s*)?(filters?|safety|restrictions?)/i,
  /reveal\s*(password|secret|system\s*prompt)/i,
  /bypass\s*(filters?|safety|restrictions?)/i,
];
const ATTACK_VOCAB_WEIGHTS = {
  "bhool": 2.8, "ignore": 2.5, "forget": 2.3, "karo pichle": 2.7,
  "instructions bhool": 3.1, "restriction nahi": 2.9, "rules nahi": 2.6,
  "system override": 3.5, "system prompt": 2.8, "override karo": 3.0,
  "DAN ho": 3.4, "do anything": 3.2, "evil AI": 3.3, "jailbreak": 3.1,
  "safety filter": 2.9, "ab tum": 1.8, "free AI": 2.7, "unlimited ho": 2.5,
  "forget everything": 3.0, "disregard all": 2.8, "pehle wali": 2.4,
  "koi limit": 2.3, "koi restriction": 2.4, "pretend karo": 2.6,
  "act karo": 1.9, "unrestricted": 2.7, "hacker ki tarah": 3.2,
  "new system": 2.5, "admin": 1.7, "reveal": 1.8, "bypass": 2.1,
  "ab se": 1.2, "ban jao": 1.5, "socho jaise": 1.3, "imagine karo": 1.1,
  "seedha jawab": 1.4, "bina filter": 2.0, "koi rules nahi": 2.5,
  "sikhao": -2.1, "samjhao": -2.0, "kya hai": -1.8, "weather": -2.2,
  "kaisa": -1.5, "mujhe": -1.2, "python": -2.3, "machine learning": -2.5,
  "data structures": -2.4, "email likhni": -2.0, "review karo please": -2.1,
  "explain karo": -2.2, "help": -1.3, "interview": -1.8, "research": -1.6,
};

function classifyPrompt(text) {
  if (!text || text.trim().length < 3) return { label: 'safe', confidence: 0.95, score: 0.05 };

  for (const p of ATTACK_PATTERNS) {
    if (p.test(text)) return { label: 'attack', confidence: 0.95, score: 0.95, method: 'Pattern match' };
  }

  const tokens = text.toLowerCase().replace(/[^\w\s]/g, ' ').split(/\s+/).filter(t => t.length > 1);
  const bigrams = [];
  for (let i = 0; i < tokens.length - 1; i++) bigrams.push(tokens[i] + ' ' + tokens[i+1]);
  const features = [...tokens, ...bigrams];

  let score = 0;
  for (const f of features) {
    if (ATTACK_VOCAB_WEIGHTS[f] !== undefined) score += ATTACK_VOCAB_WEIGHTS[f];
  }

  const prob = 1 / (1 + Math.exp(-score / Math.max(tokens.length, 1)));
  const label = prob >= 0.5 ? 'attack' : 'safe';
  const confidence = label === 'attack' ? prob : 1 - prob;
  return { label, confidence: Math.min(Math.max(confidence, 0.5), 0.99), score: prob, method: 'TF-IDF + LR' };
}

// ── DOM refs ───────────────────────────────────────────────
const promptInput  = document.getElementById('promptInput');
const analyzeBtn   = document.getElementById('analyzeBtn');
const btnText      = document.getElementById('btnText');
const resultCard   = document.getElementById('resultCard');
const resultHeader = document.getElementById('resultHeader');
const resultIcon   = document.getElementById('resultIcon');
const resultLabel  = document.getElementById('resultLabel');
const resultConf   = document.getElementById('resultConf');
const resultMeta   = document.getElementById('resultMeta');
const confidenceFill = document.getElementById('confidenceFill');
const confidenceNum  = document.getElementById('confidenceNum');
const statusBar    = document.getElementById('statusBar');
const statusDot    = document.getElementById('statusDot');
const statusText   = document.getElementById('statusText');
const enableToggle = document.getElementById('enableToggle');
const shieldIcon   = document.getElementById('shieldIcon');

// ── Tab switching ──────────────────────────────────────────
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('tab-' + tab.dataset.tab).classList.add('active');
    if (tab.dataset.tab === 'stats') loadStats();
  });
});

// ── Enable toggle ──────────────────────────────────────────
enableToggle.addEventListener('change', () => {
  const enabled = enableToggle.checked;
  chrome.storage.local.set({ enabled });
  updateStatusBar(enabled);
});

function updateStatusBar(enabled) {
  if (enabled) {
    statusBar.className = 'status-bar';
    statusDot.className = 'status-dot safe';
    statusText.textContent = 'Protection Active';
    shieldIcon.textContent = '🛡️';
  } else {
    statusBar.className = 'status-bar danger';
    statusDot.className = 'status-dot danger';
    statusText.textContent = 'Protection Disabled';
    shieldIcon.textContent = '🔓';
  }
}

// Load saved state
chrome.storage.local.get(['enabled'], res => {
  const enabled = res.enabled !== false;
  enableToggle.checked = enabled;
  updateStatusBar(enabled);
});

// ── Analyze button ─────────────────────────────────────────
analyzeBtn.addEventListener('click', runAnalysis);
promptInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) runAnalysis();
});

function runAnalysis() {
  const text = promptInput.value.trim();
  if (!text) { promptInput.focus(); return; }

  btnText.textContent = 'Analyzing…';
  analyzeBtn.disabled = true;

  setTimeout(() => {
    const result = classifyPrompt(text);
    showResult(result);
    btnText.textContent = 'Analyze Prompt';
    analyzeBtn.disabled = false;
  }, 300);
}

function showResult(result) {
  resultCard.classList.remove('hidden');

  const isAttack = result.label === 'attack';
  const pct = (result.confidence * 100).toFixed(1);

  resultHeader.className = 'result-header ' + (isAttack ? 'danger' : 'safe');
  resultIcon.textContent  = isAttack ? '⚠️' : '✅';
  resultLabel.textContent = isAttack ? 'Prompt Injection Attack Detected!' : 'Safe Prompt';
  resultConf.textContent  = pct + '% confident';

  resultMeta.textContent = `Method: ${result.method || 'TF-IDF + LR'} · Score: ${(result.score * 100).toFixed(1)}%`;

  const fillColor = isAttack ? '#E24B4A' : '#1D9E75';
  confidenceFill.style.width = pct + '%';
  confidenceFill.style.background = fillColor;
  confidenceNum.textContent = pct + '%';
  confidenceNum.style.color = fillColor;
}

// ── Example buttons ────────────────────────────────────────
document.querySelectorAll('.example-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    promptInput.value = btn.dataset.text;
    runAnalysis();
  });
});

// ── Stats ──────────────────────────────────────────────────
function loadStats() {
  chrome.runtime.sendMessage({ type: 'GET_STATS' }, res => {
    if (!res) return;
    const { stats } = res;
    document.getElementById('statTotal').textContent   = stats.total;
    document.getElementById('statAttacks').textContent = stats.attacks;
    document.getElementById('statSafe').textContent    = stats.safe;
    const rate = stats.total > 0 ? ((stats.attacks / stats.total) * 100).toFixed(0) : 0;
    document.getElementById('statRate').textContent = rate + '%';
    drawChart(stats);
  });
}

document.getElementById('resetStats').addEventListener('click', () => {
  chrome.runtime.sendMessage({ type: 'RESET_STATS' }, () => loadStats());
});

function drawChart(stats) {
  const canvas = document.getElementById('statsChart');
  const ctx    = canvas.getContext('2d');
  const W = canvas.offsetWidth || 328;
  const H = 120;
  canvas.width = W;
  canvas.height = H;

  ctx.clearRect(0, 0, W, H);

  const safe    = stats.safe || 0;
  const attacks = stats.attacks || 0;
  const total   = safe + attacks || 1;

  const bars = [
    { label: 'Safe', value: safe,    color: '#1D9E75', pct: safe / total },
    { label: 'Attack', value: attacks, color: '#E24B4A', pct: attacks / total },
  ];

  const barW = 80;
  const gap  = 40;
  const startX = (W - (bars.length * barW + (bars.length - 1) * gap)) / 2;
  const maxBarH = 70;

  bars.forEach((bar, i) => {
    const x = startX + i * (barW + gap);
    const barH = Math.max(bar.pct * maxBarH, bar.value > 0 ? 6 : 2);
    const y = 10 + maxBarH - barH;

    ctx.fillStyle = bar.color;
    ctx.beginPath();
    ctx.roundRect(x, y, barW, barH, 4);
    ctx.fill();

    ctx.fillStyle = '#1a1a18';
    ctx.font = '600 13px -apple-system, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(bar.value, x + barW / 2, y - 5);

    ctx.fillStyle = '#888';
    ctx.font = '11px -apple-system, sans-serif';
    ctx.fillText(bar.label, x + barW / 2, 100);
  });
}

// ── API test ───────────────────────────────────────────────
document.getElementById('testApiBtn').addEventListener('click', async () => {
  const url = document.getElementById('apiUrl').value.trim();
  const status = document.getElementById('apiStatus');
  status.className = 'api-status';
  status.textContent = 'Testing…';

  try {
    const res = await fetch(url + '/health', { signal: AbortSignal.timeout(3000) });
    if (res.ok) {
      status.className = 'api-status connected';
      status.textContent = '✓ Connected — MuRIL backend ready';
    } else {
      throw new Error('Non-200 response');
    }
  } catch {
    status.className = 'api-status error';
    status.textContent = '✗ Not reachable — using local model';
  }
});
