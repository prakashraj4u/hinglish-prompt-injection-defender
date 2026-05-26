// ============================================================
// Background Service Worker — Hinglish Prompt Defender
// ============================================================

let stats = { total: 0, attacks: 0, safe: 0 };

// Load persisted stats on startup
chrome.storage.local.get(['stats'], (result) => {
  if (result.stats) stats = result.stats;
});

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (msg.type === 'DETECTION') {
    const { result } = msg;
    stats.total++;
    if (result && result.label === 'attack') {
      stats.attacks++;
      // Update badge on the extension icon
      chrome.action.setBadgeText({ text: '!', tabId: sender.tab.id });
      chrome.action.setBadgeBackgroundColor({ color: '#E24B4A', tabId: sender.tab.id });
    } else {
      stats.safe++;
      chrome.action.setBadgeText({ text: '', tabId: sender.tab.id });
    }
    chrome.storage.local.set({ stats });
    sendResponse({ ok: true });
  }

  if (msg.type === 'GET_STATS') {
    sendResponse({ stats });
  }

  if (msg.type === 'RESET_STATS') {
    stats = { total: 0, attacks: 0, safe: 0 };
    chrome.storage.local.set({ stats });
    sendResponse({ ok: true });
  }

  if (msg.type === 'CLEAR_BADGE') {
    chrome.action.setBadgeText({ text: '', tabId: sender.tab?.id });
    sendResponse({ ok: true });
  }

  return true;
});
