/**
 * AI Traffic Management System - Client Utilities
 * Toast notifications, API helpers, signal state management
 */

// ── Toast Notification System ──────────────────────────────────────────────────
(function () {
  const container = document.createElement('div');
  container.id = 'toast-container';
  document.body.appendChild(container);

  window.showToast = function (msg, type = 'info', duration = 3500) {
    const toast = document.createElement('div');
    const icons = { success: '✅', error: '❌', warning: '⚠️', info: 'ℹ️', ambulance: '🚨' };
    toast.className = `toast ${type}`;
    toast.innerHTML = `<span>${icons[type] || ''}</span> ${msg}`;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s';
      setTimeout(() => toast.remove(), 300);
    }, duration);
  };
})();

// ── API Helper ─────────────────────────────────────────────────────────────────
window.api = {
  async post(url, body = {}) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body)
    });
    return res.json();
  },
  async get(url) {
    const res = await fetch(url);
    return res.json();
  }
};

// ── Signal State Helper ────────────────────────────────────────────────────────
window.SignalColors = {
  GREEN:  { bg: 'var(--green)',  text: '#000', badge: 'badge-green'  },
  RED:    { bg: 'var(--red)',    text: '#fff', badge: 'badge-red'    },
  YELLOW: { bg: 'var(--yellow)', text: '#000', badge: 'badge-yellow' },
};

// ── Density → Color ────────────────────────────────────────────────────────────
window.densityColor = function (density) {
  const map = {
    EMPTY:    'var(--muted)',
    LOW:      'var(--green)',
    MEDIUM:   'var(--yellow)',
    HIGH:     'var(--orange)',
    CRITICAL: 'var(--red)',
  };
  return map[density] || 'var(--muted)';
};

// ── Format seconds to MM:SS ────────────────────────────────────────────────────
window.formatTime = function (seconds) {
  const m = Math.floor(seconds / 60);
  const s = seconds % 60;
  return m > 0 ? `${m}m ${s}s` : `${s}s`;
};

// ── Confirm dialog helper ──────────────────────────────────────────────────────
window.confirmAction = function (msg, fn) {
  if (confirm(msg)) fn();
};

// ── Keyboard shortcuts ─────────────────────────────────────────────────────────
document.addEventListener('keydown', e => {
  if (e.key === 'r' && e.ctrlKey) {
    e.preventDefault();
    location.reload();
  }
});

// ── Connection status ──────────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  const s = typeof io !== 'undefined' ? io() : null;
  if (!s) return;

  s.on('connect', () => {
    showToast('Connected to ATMS Server', 'success', 2000);
  });
  s.on('disconnect', () => {
    showToast('Disconnected from server — retrying...', 'error', 5000);
  });
  s.on('ambulance_alert', d => {
    showToast(`🚨 AMBULANCE on Lane ${d.lane} — Priority Active!`, 'ambulance', 6000);
  });
});
