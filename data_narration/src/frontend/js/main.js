const API_BASE = '';

async function fetchFocusOfTheDay() {
  const statusEl = document.getElementById('status');
  statusEl.textContent = "Generating today's focus...";
  statusEl.style.display = 'block';
  try {
    const res = await fetch(`${API_BASE}/api/focus-of-the-day`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ user_metrics: {}, preferences: {} })
    });
    const data = await res.json();
    if (data.status === 'loading') {
      statusEl.textContent = 'Knowledge base loading, please retry in a moment...';
      statusEl.style.display = 'block';
      return;
    }
    if (data.error && data.error === 'rag_not_initialized') {
      statusEl.textContent = 'Knowledge not initialized. Run the initializer script.';
      statusEl.style.display = 'block';
      return;
    }
    statusEl.textContent = '';
    statusEl.style.display = 'none';

    document.getElementById('overviewText').textContent = data.overview || '—';
    document.getElementById('nudgeText').textContent = data.motivational_nudge || '—';
    // Prefer server-provided key_takeaway; else derive from overview
    const key = (data.key_takeaway && data.key_takeaway.trim()) ? data.key_takeaway.trim() : (data.overview || '').split(/\.\s/)[0] + '.';
    const keyTakeawayEl = document.getElementById('keyTakeaway');
    if (keyTakeawayEl && key) keyTakeawayEl.textContent = key;
    // Rotate a small micro-quote for variety
    const mq = document.getElementById('microQuote');
    if (mq) {
      const quotes = [
        'Small daily practice compounds into big results.',
        'Aim for progress over perfection.',
        'One focused drill beats ten unfocused reps.'
      ];
      mq.textContent = quotes[Math.floor(Math.random() * quotes.length)];
    }
    const freestyleBtn = document.getElementById('freestyleBtn');
    if (freestyleBtn) {
      // Keep a consistent link; could append query params if needed later
      freestyleBtn.href = '/learning?course=freestyle';
    }

    // Populate recommendations in the Focus card
    const recsList = document.getElementById('recsList');
    if (recsList) {
      recsList.innerHTML = '';
      (data.recommendations || []).slice(0, 3).forEach((rec) => {
        const li = document.createElement('li');
        li.textContent = typeof rec === 'string' ? rec : JSON.stringify(rec);
        recsList.appendChild(li);
      });
    }

    // Populate roadmap on the right
    const roadmap = document.getElementById('roadmapList');
    if (roadmap) {
      roadmap.innerHTML = '';
      // Helper: derive a readable title from link slug
      const slugToTitle = (url) => {
        if (!url) return '';
        try {
          const u = new URL(url, window.location.origin);
          const slug = (u.searchParams.get('course') || u.pathname.split('/').pop() || '').replace(/[-_]+/g, ' ').trim();
          return slug ? slug.replace(/\b\w/g, (c) => c.toUpperCase()) : '';
        } catch {
          const slug = (url || '').split('?').pop() || '';
          return slug.replace(/[-_]+/g, ' ').trim();
        }
      };

      const items = (data.roadmap || []).slice(0, 5).map((item, idx) => {
        // Allow string or object
        if (typeof item === 'string') {
          return { title: item, link: '#', displayText: item };
        }
        const title = (item && item.title) || slugToTitle(item && item.link) || `Lesson ${idx + 1}`;
        return { title, link: (item && item.link) || '#', displayText: title };
      });
      items.forEach((item) => {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.className = 'roadmap-btn';
        a.href = item.link || '#';
        a.target = '_blank';
        a.rel = 'noopener';
        a.setAttribute('aria-label', `Open course ${item.title}`);
        const left = document.createElement('span');
        left.className = 'left';
        const text = document.createElement('span');
        text.className = 'title';
        const sentence = (item.displayText || item.title || '').toString().trim();
        text.textContent = sentence ? `${sentence}.` : 'Open lesson.';
        const chev = document.createElement('span');
        chev.className = 'chev';
        chev.textContent = '›';
        left.appendChild(text);
        a.appendChild(left);
        a.appendChild(chev);
        li.appendChild(a);
        roadmap.appendChild(li);
      });

      // Update progress bar based on completed items from localStorage
      try {
        const done = JSON.parse(localStorage.getItem('roadmap_done') || '[]');
        const total = items.length || 1;
        const completed = items.filter((it) => done.includes(it.title)).length;
        const pct = Math.round((completed / total) * 100);
        const bar = document.getElementById('roadmapProgressBar');
        const label = document.getElementById('roadmapProgressLabel');
        if (bar) bar.style.width = `${pct}%`;
        if (label) label.textContent = `${pct}% complete`;
      } catch {}
    }

    // Analytics images are optional. Only render if the container exists.
    const grid = document.getElementById('analyticsGrid');
    if (grid) {
      grid.innerHTML = '';
      (data.analytics_images || []).forEach((src) => {
        const img = document.createElement('img');
        img.src = src;
        img.alt = 'Analytics';
        grid.appendChild(img);
      });
    }
  } catch (e) {
    if (statusEl) {
      statusEl.textContent = 'Error generating focus of the day. Check server logs.';
      statusEl.style.display = 'block';
    }
    console.error('focus-of-the-day error:', e);
  }
}

document.getElementById('refreshBtn')?.addEventListener('click', () => fetchFocusOfTheDay());

window.addEventListener('DOMContentLoaded', () => {
  fetchFocusOfTheDay();
});


