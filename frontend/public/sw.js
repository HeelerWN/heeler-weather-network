// Heeler Weather Network — Lightweight PWA Service Worker (Web Push Severe Alerts; zero stale JS/HTML caching)

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  // Purge any legacy shell caches (v1/v2) so stale index.html or JS chunks can never break tab switching
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

// Let the browser & Cloudflare's global edge handle all HTML/JS/CSS/API caching natively
// so newly deployed builds never collide with stale Service Worker caches.

// RFC 8291 Web Push lock-screen severe weather alert handler (Android Chrome, iOS 16.4+ Home Screen PWA, Desktop)
self.addEventListener('push', (event) => {
  let data = {
    title: 'Heeler Weather Network — Severe Weather Alert',
    body: 'A new National Weather Service alert has been issued for Arkansas.',
    tag: 'heeler-weather-alert',
    url: '/',
    urgent: true,
  };
  if (event.data) {
    try {
      const parsed = event.data.json();
      if (parsed && typeof parsed === 'object') {
        if (typeof parsed.title === 'string' && parsed.title.trim()) {
          data.title = parsed.title.trim().slice(0, 140);
        }
        if (typeof parsed.body === 'string' && parsed.body.trim()) {
          data.body = parsed.body.trim().slice(0, 400);
        }
        if (typeof parsed.tag === 'string' && /^[a-zA-Z0-9._:-]{1,80}$/.test(parsed.tag)) {
          data.tag = parsed.tag;
        }
        if (
          typeof parsed.url === 'string' &&
          parsed.url.startsWith('/') &&
          !parsed.url.startsWith('//') &&
          !parsed.url.includes('\\')
        ) {
          data.url = parsed.url.slice(0, 200);
        }
        if (typeof parsed.urgent === 'boolean') {
          data.urgent = parsed.urgent;
        }
      }
    } catch {
      const txt = event.data.text();
      if (txt) data.body = String(txt).trim().slice(0, 400);
    }
  }

  const options = {
    body: data.body,
    icon: '/icon-192.png',
    badge: '/icon-192.png',
    tag: data.tag || 'heeler-weather-alert',
    renotify: true,
    requireInteraction: Boolean(data.urgent),
    vibrate: data.urgent ? [250, 120, 250, 120, 400] : [180, 100, 180],
    data: { url: data.url || '/' },
  };

  event.waitUntil(self.registration.showNotification(data.title, options));
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const rawTarget = (event.notification.data && event.notification.data.url) || '/';
  let resolvedHref = self.location.origin + '/';
  try {
    const parsed = new URL(rawTarget, self.location.origin);
    if (parsed.origin === self.location.origin) {
      resolvedHref = parsed.href;
    }
  } catch {
    // keep default same-origin root
  }

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then(async (clients) => {
      for (const client of clients) {
        let sameOrigin = false;
        try {
          sameOrigin = new URL(client.url).origin === self.location.origin;
        } catch {
          sameOrigin = false;
        }
        if (sameOrigin && 'focus' in client) {
          if ('navigate' in client && client.url !== resolvedHref) {
            try {
              await client.navigate(resolvedHref);
            } catch {
              // ignore navigation errors on unfocused windows
            }
          }
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(resolvedHref);
      }
      return undefined;
    })
  );
});
