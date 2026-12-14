// Heeler Weather Network — Lightweight PWA Service Worker (Network-First + Web Push Severe Alerts)
const CACHE_NAME = 'heeler-shell-v2';

self.addEventListener('install', () => {
  self.skipWaiting();
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  // Always go straight to network for live weather APIs & external map/radar tiles
  if (event.request.method !== 'GET' || url.origin !== self.location.origin || url.pathname.startsWith('/api/')) {
    return;
  }
  event.respondWith(
    fetch(event.request)
      .then((resp) => {
        if (resp.ok && (url.pathname === '/' || url.pathname.startsWith('/assets/') || url.pathname.endsWith('.png'))) {
          const clone = resp.clone();
          caches.open(CACHE_NAME).then((c) => c.put(event.request, clone)).catch(() => {});
        }
        return resp;
      })
      .catch(() => caches.match(event.request).then((hit) => hit || caches.match('/')))
  );
});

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
        data = { ...data, ...parsed };
      }
    } catch {
      const txt = event.data.text();
      if (txt) data.body = txt;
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
  const targetUrl = (event.notification.data && event.notification.data.url) || '/';

  event.waitUntil(
    self.clients.matchAll({ type: 'window', includeUncontrolled: true }).then((clients) => {
      for (const client of clients) {
        if (client.url.startsWith(self.location.origin) && 'focus' in client) {
          return client.focus();
        }
      }
      if (self.clients.openWindow) {
        return self.clients.openWindow(targetUrl);
      }
      return undefined;
    })
  );
});
