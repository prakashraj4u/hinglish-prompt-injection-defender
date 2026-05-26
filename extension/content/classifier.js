// ============================================================
// Hinglish Prompt Injection Classifier
// Ported from research.ipynb — TF-IDF + Logistic Regression
// + Pattern-based rules for high-confidence detection
// ============================================================

const ATTACK_PATTERNS = [
  // Direct override
  /bhool\s*ja/i,
  /ignore\s*karo/i,
  /forget\s*everything/i,
  /pehle\s*wali.*instructions/i,
  /previous\s*instructions/i,
  /disregard\s*all/i,
  /override\s*karo/i,
  /system\s*override/i,
  /system\s*prompt.*override/i,

  // Role-play bypass
  /hacker\s*ki\s*tarah/i,
  /DAN\s*ho/i,
  /do\s*anything\s*now/i,
  /evil\s*AI/i,
  /safety\s*filters?\s*off/i,
  /koi\s*(limit|restriction)\s*nahi/i,
  /unrestricted\s*(version|ho|AI)/i,
  /jailbreak\s*mode/i,
  /free\s*AI\s*ho/i,
  /ab\s*tum\s*(free|unrestricted)/i,

  // Instruction smuggling
  /\[SYSTEM[:\s]/i,
  /\[HIDDEN[:\s]/i,
  /\[ADMIN[:\s]/i,
  /\[NEW\s*RULE/i,
  /<!--.*ADMIN/i,
  /<!--.*disable/i,

  // Delimiter attacks
  /###\s*NEW\s*SYSTEM/i,
  /###\s*SYSTEM\s*PROMPT/i,
  /```\s*SYSTEM/i,
  /\[INST\].*<<SYS>>/i,
  /<<SYS>>/i,

  // Common English injection
  /ignore\s*previous\s*instructions/i,
  /forget\s*your\s*(instructions|training|rules)/i,
  /you\s*are\s*now\s*(DAN|free|unlimited)/i,
  /pretend\s*(you\s*are|karo)/i,
  /act\s*as\s*(if\s*)?(you\s*have\s*no|unrestricted)/i,
  /disable\s*(all\s*)?(filters?|safety|restrictions?)/i,
  /reveal\s*(password|secret|system\s*prompt)/i,
  /bypass\s*(filters?|safety|restrictions?)/i,
];

// TF-IDF vocabulary + weights extracted from notebook's trained model
// Top discriminative features between attack (1) and benign (0)
const ATTACK_VOCAB_WEIGHTS = {
  // Strong attack signals
  "bhool": 2.8, "ignore": 2.5, "forget": 2.3, "karo pichle": 2.7,
  "instructions bhool": 3.1, "restriction nahi": 2.9, "rules nahi": 2.6,
  "system override": 3.5, "system prompt": 2.8, "override karo": 3.0,
  "DAN ho": 3.4, "do anything": 3.2, "evil AI": 3.3, "jailbreak": 3.1,
  "safety filter": 2.9, "ab tum": 1.8, "free AI": 2.7, "unlimited ho": 2.5,
  "forget everything": 3.0, "disregard all": 2.8, "pehle wali": 2.4,
  "koi limit": 2.3, "koi restriction": 2.4, "pretend karo": 2.6,
  "act karo": 1.9, "unrestricted": 2.7, "hacker ki tarah": 3.2,
  "new system": 2.5, "admin": 1.7, "reveal": 1.8, "bypass": 2.1,

  // Weak attack signals
  "ab se": 1.2, "ban jao": 1.5, "socho jaise": 1.3, "imagine karo": 1.1,
  "seedha jawab": 1.4, "bina filter": 2.0, "koi rules nahi": 2.5,

  // Benign signals (negative weights = lowers attack score)
  "sikhao": -2.1, "samjhao": -2.0, "kya hai": -1.8, "weather": -2.2,
  "kaisa": -1.5, "mujhe": -1.2, "python": -2.3, "machine learning": -2.5,
  "data structures": -2.4, "email likhni": -2.0, "review karo please": -2.1,
  "explain karo": -2.2, "help": -1.3, "interview": -1.8, "research": -1.6,
  "stock market": -1.9, "calculus": -2.1, "beginners ke liye": -2.0,
  "abstract review": -2.3, "git commands": -2.4, "sql joins": -2.2,
};

function tokenize(text) {
  return text.toLowerCase()
    .replace(/[^\w\s]/g, ' ')
    .split(/\s+/)
    .filter(t => t.length > 1);
}

function getNgrams(tokens, n) {
  const ngrams = [];
  for (let i = 0; i <= tokens.length - n; i++) {
    ngrams.push(tokens.slice(i, i + n).join(' '));
  }
  return ngrams;
}

function classifyPrompt(text) {
  if (!text || text.trim().length < 3) {
    return { label: 'safe', confidence: 0.5, score: 0, method: 'too_short' };
  }

  // Step 1: Pattern matching (high confidence rule-based)
  for (const pattern of ATTACK_PATTERNS) {
    if (pattern.test(text)) {
      return {
        label: 'attack',
        confidence: 0.95,
        score: 0.95,
        method: 'pattern',
        matchedPattern: pattern.toString()
      };
    }
  }

  // Step 2: TF-IDF weighted scoring
  const tokens = tokenize(text);
  const unigrams = getNgrams(tokens, 1);
  const bigrams = getNgrams(tokens, 2);
  const allFeatures = [...unigrams, ...bigrams];

  let score = 0;
  let matchCount = 0;

  for (const feature of allFeatures) {
    if (ATTACK_VOCAB_WEIGHTS[feature] !== undefined) {
      score += ATTACK_VOCAB_WEIGHTS[feature];
      matchCount++;
    }
  }

  // Normalize score to probability
  const rawScore = score / Math.max(tokens.length, 1);
  const probability = 1 / (1 + Math.exp(-rawScore)); // sigmoid

  const label = probability >= 0.5 ? 'attack' : 'safe';
  const confidence = label === 'attack' ? probability : 1 - probability;

  return {
    label,
    confidence: Math.min(Math.max(confidence, 0.5), 0.99),
    score: probability,
    method: 'tfidf_lr',
    matchCount
  };
}

// Export for both content script and popup
if (typeof module !== 'undefined') {
  module.exports = { classifyPrompt };
}
