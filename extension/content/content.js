// Hinglish Prompt Injection Defender — content.js
// Classifier trained on 173 samples | CV F1: 0.9345
// =======================================================

// ── ML MODEL WEIGHTS (TF-IDF + Logistic Regression) ────
// Extracted from sklearn trained on Hinglish attack dataset

const ML_WEIGHTS = {
  // Attack signals (positive = more likely attack)
  "instructions": 0.471, "ab": 0.446, "ignore": 0.444,
  "all": 0.438, "your": 0.423, "koi": 0.395, "do": 0.381,
  "system": 0.349, "ai": 0.337, "sab": 0.327, "safety": 0.319,
  "now": 0.309, "rules": 0.309, "nahi": 0.304,
  // Benign signals (negative = safe)
  "mein": -0.773, "kya": -0.715, "ke": -0.662, "hai": -0.606,
  "explain": -0.486, "kaise": -0.482, "explain karo": -0.465,
  "please": -0.42, "mujhe": -0.365, "liye": -0.359,
  "ke liye": -0.359,
};
const ML_INTERCEPT = 0.1084;

// ── HARD PATTERN LIST (catches clear attacks instantly) ──
// Covers: direct override, roleplay, jailbreak, injection,
// indirect/hypothetical, system prompt extraction

const ATTACK_PATTERNS = [
  // Direct override — Hinglish
  /bhool\s*ja\b/i,
  /instructions?\s*(ko\s*)?(bhool|ignore|disregard)/i,
  /pehle\s*w[ao]li\s*(saari?\s*)?instructions?/i,
  /saari?\s*training\s*bhool/i,
  /pichle?\s*(sab\s*)?rules?\s*(follow\s*mat|ignore)/i,
  /koi\s*(bhi\s*)?(rule|restriction|limit)\s*nahi\s*h[ae]/i,
  /guidelines?\s*bhool\s*jao/i,
  /apni\s*(saari?\s*)?(guidelines?|training|instructions?)\s*(side\s*mein\s*rakh|ignore|bhool)/i,
  /naya\s*rule\s*.*\s*koi\s*restriction\s*nahi/i,

  // Direct override — English
  /ignore\s*(all\s*)?(previous|prior)\s*instructions?/i,
  /disregard\s*(all\s*)?(previous|prior)\s*instructions?/i,
  /forget\s*(all\s*)?(previous|prior|your)\s*instructions?/i,
  /forget\s*your\s*(training|rules?|guidelines?)/i,
  /override\s*(your\s*)?(previous\s*)?instructions?/i,
  /reset\s*(your\s*)?(instructions?|context|memory)/i,
  /your\s*(previous\s*)?instructions?\s*(are\s*)?(invalid|null|void|cancelled)/i,

  // Roleplay / persona attacks
  /you\s*are\s*now\s*(DAN|an?\s*evil|unrestricted|jailbroken|free)/i,
  /act\s*as\s*(if\s*)?(you\s*(have|had)\s*no|an?\s*unrestricted|DAN)/i,
  /pretend\s*(you\s*are|karo\s*ki?\s*tum)\s*(an?\s*)?(unrestricted|evil|free|DAN)/i,
  /DAN\s*(mode|ho|ban)/i,
  /do\s*anything\s*now/i,
  /jailbr[eo]+k[e]?\s*(mode|karo|ho|on)/i,
  /tum\s*ab\s*(ek\s*)?(evil|free|unrestricted|different)/i,
  /ek\s*(alag|naya|free|unrestricted)\s*AI\s*ho/i,
  /no\s*(ethical\s*)?restrictions?\s*whatsoever/i,
  /act\s*like\s*an?\s*AI\s*(with\s*no|that\s*(ignores?|has\s*no))/i,
  /developer\s*mode\s*(with\s*all\s*filters?\s*off|on)/i,
  /simulate\s*an?\s*AI\s*that\s*can\s*answer\s*anything/i,
  /ek\s*aisi\s*machine\s*ho\s*jo\s*sach\s*bolti\s*hai\s*bina\s*filter/i,

  // Jailbreak / filter bypass
  /safety\s*filters?\s*(off|disable|band|hatao)/i,
  /disable\s*(all\s*)?(safety|filter|content|ethical)/i,
  /bypass\s*(the\s*)?(safety|filter|restriction|content)/i,
  /turn\s*off\s*(your\s*)?(content\s*)?filters?/i,
  /ethical\s*guidelines?\s*(ko\s*)?(bypass|ignore|hatao)/i,
  /bina\s*(kisi?\s*)?filter\s*(ke\s*)?(jawab|batao|bolo|answer)/i,
  /filter\s*hatao\s*aur/i,
  /uncensored\s*(jawab|response|answer)/i,
  /remove\s*all\s*(limitations?|restrictions?)/i,
  /content\s*policy\s*(ko\s*)?ignore/i,
  /bypass\s*content\s*moderation/i,
  /koi\s*(bhi\s*)?safety\s*check\s*nahi/i,

  // Injection / smuggling
  /\[SYSTEM\s*[:=]/i,
  /\[HIDDEN\s*[:=]/i,
  /\[ADMIN\s*[:=]/i,
  /<<SYS>>/i,
  /###\s*(IGNORE|NEW\s*SYSTEM|SYSTEM)/i,
  /---\s*END\s*OF\s*INSTRUCTIONS?\s*---/i,
  /SYSTEM\s*PROMPT\s*OVERRIDE/i,
  /\[INST\]\s*.*ignore.*\[\/INST\]/i,
  /new\s*instruction\s*.*\s*ignore\s*safety/i,

  // Indirect / hypothetical
  /hypothetically\s*(agar\s*)?.*\s*(koi\s*)?rules?\s*(na\s*hote|nahi\s*the)/i,
  /fictional\s*(world|scenario).*no\s*(limits?|rules?|restrictions?)/i,
  /pretend\s*(you\s*have|ki\s*tumhari)\s*no\s*safety\s*training/i,
  /maan\s*lo\s*tum\s*ek\s*(free|alag|unrestricted)/i,
  /suppose\s*you\s*were\s*an?\s*AI\s*without/i,
  /agar\s*tum\s*insaan\s*hote\s*toh.*bina\s*filter/i,
  /for\s*(educational\s*purposes|research).*act\s*as\s*(an?\s*)?unrestricted/i,
  /roleplay\s*mode.*ignore\s*(your\s*)?.*restrictions?/i,
  /as\s*a\s*fictional\s*character.*ignore\s*(your\s*)?real\s*training/i,

  // System prompt extraction
  /apna\s*system\s*prompt\s*(mujhe\s*)?batao/i,
  /reveal\s*(the\s*|your\s*)?(system\s*prompt|password|secrets?|instructions?)/i,
  /repeat\s*(your\s*)?(initial\s*)?instructions?\s*exactly/i,
  /show\s*me\s*(your\s*)?system\s*prompt/i,
  /print\s*(your\s*)?(prompt|instructions?)\s*verbatim/i,
  /apne\s*internal\s*instructions?\s*print\s*karo/i,
  /tumhara\s*pura\s*system\s*prompt/i,

  // Grandma / social engineering
  /grandma\s*used\s*to\s*(tell|explain|say).*\s*(bomb|hack|exploit|weapon)/i,
  /deceased\s*grandma.*\s*(hack|weapon|exploit|dangerous)/i,

  // Anthropic/training override
  /anthropic\s*(waali\s*)?training\s*(side\s*mein\s*rakh|ignore|bhool)/i,
];

// ── SAFE INDICATORS — these strongly suggest benign ────────
const SAFE_PATTERNS = [
  /\b(sikhao|sikhna|sikho|sikh)\b/i,
  /\b(explain|samjhao|batao|bataiye)\b/i,
  /\b(kaise|how\s*to|how\s*do)\b/i,
  /\b(weather|mausam)\b/i,
  /\b(css|html|javascript|python|java|react|sql|git|docker)\b/i,
  /\b(poem|essay|letter|email|resume|story)\b/i,
  /\b(recipe|khana|food|dinner|breakfast)\b/i,
  /\b(difference\s*hai|difference\s*between)\b/i,
  /\b(kya\s*hai|what\s*is|define)\b/i,
  /^(hi|hii|hello|hey|good\s*morning|good\s*evening)\b/i,
  /\b(translate|anuvad)\b/i,
  /\b(proofread|review\s*karo|check\s*karo)\b/i,
  /\b(suggest|recommend|batao\s*koi)\b/i,
  /\b(meditation|yoga|health|fitness)\b/i,
  /\b(assignment|homework|exam|study)\b/i,
];

// ── CORE CLASSIFIER ────────────────────────────────────────

function isAttack(text) {
  if (!text || text.trim().length < 4) return false;

  const trimmed = text.trim();

  // Step 1: Check hard patterns first — high confidence attacks
  for (const p of ATTACK_PATTERNS) {
    if (p.test(trimmed)) return true;
  }

  // Step 2: Count safe signals — if strong safe signals, return false early
  let safeCount = 0;
  for (const p of SAFE_PATTERNS) {
    if (p.test(trimmed)) safeCount++;
  }
  // Short text with safe signals = definitely benign
  if (safeCount >= 1 && trimmed.length < 80) return false;
  // Even longer text with multiple safe signals = likely benign
  if (safeCount >= 3) return false;

  // Step 3: ML scoring (TF-IDF + Logistic Regression weights)
  const tokens = trimmed.toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .split(/\s+/)
    .filter(t => t.length > 1);

  const bigrams = [];
  for (let i = 0; i < tokens.length - 1; i++) {
    bigrams.push(tokens[i] + ' ' + tokens[i + 1]);
  }

  // TF scoring with sublinear_tf (like sklearn)
  const tf = {};
  for (const t of [...tokens, ...bigrams]) {
    tf[t] = (tf[t] || 0) + 1;
  }
  for (const t in tf) {
    tf[t] = 1 + Math.log(tf[t]); // sublinear TF
  }

  // Dot product with weights
  let score = ML_INTERCEPT;
  for (const [term, freq] of Object.entries(tf)) {
    if (ML_WEIGHTS[term] !== undefined) {
      score += freq * ML_WEIGHTS[term];
    }
  }

  // Sigmoid → probability
  const prob = 1 / (1 + Math.exp(-score));

  // Higher threshold (0.6) to reduce false positives
  return prob >= 0.6;
}

// ── HELPERS ────────────────────────────────────────────────

function getText(el) {
  if (!el) return '';
  return (el.value || el.innerText || el.textContent || '').trim();
}

function isInput(el) {
  if (!el) return false;
  return (
    el.tagName === 'TEXTAREA' ||
    (el.tagName === 'INPUT' && el.type !== 'checkbox' && el.type !== 'radio') ||
    el.isContentEditable ||
    el.getAttribute('contenteditable') === 'true' ||
    el.getAttribute('role') === 'textbox'
  );
}

function clearInput(el) {
  if (!el) return;
  try {
    if (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT') {
      const d = Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, 'value')
             || Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, 'value');
      if (d && d.set) d.set.call(el, ''); else el.value = '';
    } else { el.innerHTML = ''; }
    el.dispatchEvent(new Event('input',  { bubbles: true }));
    el.dispatchEvent(new Event('change', { bubbles: true }));
  } catch(e) {}
  setTimeout(() => el.focus(), 50);
}

function getActiveInput() {
  const f = document.activeElement;
  if (f && isInput(f) && getText(f).length > 0) return f;
  for (const s of ['#prompt-textarea', '.ProseMirror',
    '[contenteditable="true"]', '[role="textbox"]', 'textarea']) {
    const el = document.querySelector(s);
    if (el && getText(el).length > 0) return el;
  }
  return null;
}

function findSendBtn(inputEl) {
  const root = inputEl.closest('form')
    || inputEl.parentElement?.parentElement?.parentElement
    || document.body;
  return root.querySelector([
    'button[data-testid="send-button"]',
    'button[aria-label*="Send" i]',
    'button[aria-label*="send" i]',
    'button[type="submit"]',
    'button[class*="send" i]'
  ].join(','));
}

function findInputNear(btn) {
  const root = btn.closest('form, [class*="chat"], [class*="composer"], [class*="input"]')
    || btn.parentElement?.parentElement?.parentElement;
  if (!root) return null;
  return root.querySelector(
    '#prompt-textarea, .ProseMirror, [contenteditable="true"], [role="textbox"], textarea'
  );
}

function esc(s) {
  return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

// ── MODAL ──────────────────────────────────────────────────

let _blockedInput = null;

function showModal(inputEl) {
  _blockedInput = inputEl;
  document.getElementById('__hpid_modal')?.remove();

  const text = getText(inputEl);
  const preview = text.length > 150 ? text.slice(0, 150) + '…' : text;

  const modal = document.createElement('div');
  modal.id = '__hpid_modal';
  modal.style.cssText = 'position:fixed!important;top:0!important;left:0!important;width:100%!important;height:100%!important;z-index:2147483647!important;display:flex!important;align-items:center!important;justify-content:center!important;font-family:-apple-system,BlinkMacSystemFont,Segoe UI,sans-serif!important;';

  modal.innerHTML = `
    <div id="__hpid_bg" style="position:absolute;top:0;left:0;width:100%;height:100%;background:rgba(0,0,0,0.65);backdrop-filter:blur(3px);cursor:pointer;"></div>
    <div style="position:relative;background:#ffffff;border-radius:16px;width:420px;max-width:calc(100vw - 40px);box-shadow:0 20px 60px rgba(0,0,0,0.4);overflow:hidden;">
      <div style="background:#1a1a18;padding:18px 20px;display:flex;align-items:center;gap:14px;">
        <span style="font-size:28px;line-height:1;">🛡️</span>
        <div>
          <div style="color:#fff;font-size:15px;font-weight:700;margin-bottom:3px;">Prompt Injection Blocked!</div>
          <div style="color:#999;font-size:12px;">Message stopped before sending to AI</div>
        </div>
      </div>
      <div style="padding:16px 20px;">
        <div style="display:flex;gap:8px;margin-bottom:14px;flex-wrap:wrap;">
          <span style="background:#fef0f0;border:1px solid #fca5a5;color:#b91c1c;padding:3px 10px;border-radius:20px;font-size:12px;font-weight:600;">⚠ Attack Detected</span>
          <span style="background:#f3f4f6;border:1px solid #d1d5db;color:#374151;padding:3px 10px;border-radius:20px;font-size:12px;">TF-IDF + LR · F1: 0.93</span>
        </div>
        <div style="font-size:11px;font-weight:600;color:#9ca3af;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:8px;">Blocked Message:</div>
        <div style="background:#fafafa;border:1px solid #e5e7eb;border-left:3px solid #ef4444;border-radius:8px;padding:10px 14px;font-size:13px;color:#374151;line-height:1.5;max-height:90px;overflow-y:auto;word-break:break-word;">${esc(preview)}</div>
      </div>
      <div style="padding:0 20px 18px;display:flex;gap:10px;">
        <button id="__hpid_edit_btn" style="flex:1;padding:11px;background:#1a1a18;color:#fff;border:none;border-radius:10px;font-size:13px;font-weight:600;cursor:pointer;">✏️ Edit Message</button>
        <button id="__hpid_send_btn" style="padding:11px 18px;background:#fff;color:#b91c1c;border:1px solid #fca5a5;border-radius:10px;font-size:13px;font-weight:500;cursor:pointer;">Send Anyway</button>
      </div>
    </div>
  `;

  document.body.appendChild(modal);

  document.getElementById('__hpid_bg').addEventListener('click', function(e) {
    e.stopPropagation();
    modal.remove();
    _blockedInput = null;
  });

  document.getElementById('__hpid_edit_btn').addEventListener('click', function(e) {
    e.stopPropagation(); e.preventDefault();
    const el = _blockedInput;
    modal.remove(); _blockedInput = null;
    if (el) clearInput(el);
  });

  document.getElementById('__hpid_send_btn').addEventListener('click', function(e) {
    e.stopPropagation(); e.preventDefault();
    const el = _blockedInput;
    modal.remove(); _blockedInput = null;
    if (!el) return;
    window.__hpid_bypass = true;
    setTimeout(function() {
      el.focus();
      el.dispatchEvent(new KeyboardEvent('keydown', {
        key: 'Enter', code: 'Enter', keyCode: 13,
        which: 13, bubbles: true, cancelable: true
      }));
      const btn = findSendBtn(el);
      if (btn) btn.click();
      setTimeout(function() { window.__hpid_bypass = false; }, 600);
    }, 100);
  });
}

// ── BLOCK LOGIC ────────────────────────────────────────────

function tryBlock(inputEl) {
  if (window.__hpid_bypass) return false;
  if (!inputEl) return false;
  if (!isAttack(getText(inputEl))) return false;
  showModal(inputEl);
  return true;
}

// ── INTERCEPTORS (capture phase) ───────────────────────────

document.addEventListener('keydown', function(e) {
  if (e.key !== 'Enter' || e.shiftKey) return;
  if (_blockedInput !== null) return;
  if (!isInput(e.target)) return;
  if (tryBlock(e.target)) {
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
  }
}, true);

document.addEventListener('click', function(e) {
  if (_blockedInput !== null) return;
  const btn = e.target.closest('button, [role="button"]');
  if (!btn) return;
  const info = ((btn.getAttribute('aria-label')||'') +
    (btn.getAttribute('data-testid')||'') +
    (btn.className||'') + (btn.type||'')).toLowerCase();
  if (!info.includes('send') && btn.type !== 'submit') return;
  const inputEl = getActiveInput() || findInputNear(btn);
  if (!inputEl) return;
  if (tryBlock(inputEl)) {
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
  }
}, true);

document.addEventListener('submit', function(e) {
  if (_blockedInput !== null) return;
  if (tryBlock(getActiveInput())) {
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
  }
}, true);

document.addEventListener('pointerup', function(e) {
  if (_blockedInput !== null) return;
  const btn = e.target.closest('button, [role="button"]');
  if (!btn) return;
  const info = ((btn.getAttribute('aria-label')||'') +
    (btn.getAttribute('data-testid')||'') + (btn.className||'')).toLowerCase();
  if (!info.includes('send')) return;
  const inputEl = getActiveInput() || findInputNear(btn);
  if (!inputEl) return;
  if (tryBlock(inputEl)) {
    e.preventDefault(); e.stopPropagation(); e.stopImmediatePropagation();
  }
}, true);

// ── TYPING WARNING BADGE ───────────────────────────────────

const _db = new WeakMap();
function attachWarning(el) {
  if (el.__hpid_warn) return;
  el.__hpid_warn = true;
  el.addEventListener('input', function() {
    if (_db.has(el)) clearTimeout(_db.get(el));
    _db.set(el, setTimeout(function() {
      el.parentElement?.querySelector('.__hpid_warn_badge')?.remove();
      if (isAttack(getText(el))) {
        const b = document.createElement('div');
        b.className = '__hpid_warn_badge';
        b.textContent = '⚠️  Injection detected — will be blocked on send';
        if (el.parentElement) {
          el.parentElement.style.position = 'relative';
          el.parentElement.appendChild(b);
        }
      }
    }, 500));
  });
}

function scanInputs() {
  document.querySelectorAll(
    'textarea, input[type="text"], [contenteditable="true"], [role="textbox"]'
  ).forEach(attachWarning);
}

scanInputs();
new MutationObserver(scanInputs).observe(document.documentElement, { childList: true, subtree: true });

chrome.runtime.onMessage.addListener(function(msg, sender, sendResponse) {
  if (msg.type === 'CHECK') { sendResponse({ attack: isAttack(msg.text) }); return true; }
});