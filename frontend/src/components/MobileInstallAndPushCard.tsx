import { useEffect, useState } from 'react';
import {
  BellOff,
  BellRing,
  CheckCircle2,
  Download,
  Send,
  Smartphone,
} from 'lucide-react';
import { api } from '../api';
import { isTauriDesktop } from '../desktop';
import type { ViewMode } from '../types';
import { safeStorageGet, safeStorageSet } from '../utils/sanitize';

interface Props {
  activeCounty: string;
  activeState?: string;
  locationLabel: string;
  viewMode: ViewMode;
}

interface BeforeInstallPromptEvent extends Event {
  prompt: () => Promise<void>;
  userChoice: Promise<{ outcome: 'accepted' | 'dismissed' }>;
}

function urlBase64ToUint8Array(base64String: string): Uint8Array {
  const padding = '='.repeat((4 - (base64String.length % 4)) % 4);
  const base64 = (base64String + padding).replace(/-/g, '+').replace(/_/g, '/');
  const rawData = window.atob(base64);
  const outputArray = new Uint8Array(rawData.length);
  for (let i = 0; i < rawData.length; ++i) {
    outputArray[i] = rawData.charCodeAt(i);
  }
  return outputArray;
}

function detectIsIos(): boolean {
  if (typeof navigator === 'undefined') return false;
  return /iPad|iPhone|iPod/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1);
}

function detectIsStandalone(): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.matchMedia?.('(display-mode: standalone)').matches ||
    Boolean((navigator as unknown as { standalone?: boolean }).standalone)
  );
}

export function MobileInstallAndPushCard({ activeCounty, activeState, locationLabel, viewMode }: Props) {
  const isPhone = viewMode === 'phone';
  const desktopApp = isTauriDesktop();
  const stateCode = (
    activeState ||
    locationLabel.match(/,\s*([A-Z]{2})\b/)?.[1] ||
    'AR'
  ).toUpperCase();
  const countyUnit = stateCode === 'LA' ? 'Parish' : 'County';
  const countyShort = stateCode === 'LA' ? 'Parish' : 'Co.';
  const cleanActiveCounty = activeCounty.replace(/\s+(County|Parish)$/i, '').trim() || 'White';

  const [installPrompt, setInstallPrompt] = useState<BeforeInstallPromptEvent | null>(null);
  const [installDone, setInstallDone] = useState(false);

  const [scope, setScope] = useState<'county_only' | 'statewide_severe'>(() => {
    const saved = safeStorageGet('heeler_push_scope');
    return saved === 'statewide_severe' ? 'statewide_severe' : 'county_only';
  });
  const [subscribedCounty, setSubscribedCounty] = useState<string | null>(() =>
    safeStorageGet('heeler_push_county')
  );
  const [subscribedLocation, setSubscribedLocation] = useState<string | null>(() =>
    safeStorageGet('heeler_push_location')
  );
  const [subscribedEndpoint, setSubscribedEndpoint] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const isIos = detectIsIos();
  const isStandalone = detectIsStandalone();
  const pushSupported =
    !desktopApp &&
    typeof window !== 'undefined' &&
    'serviceWorker' in navigator &&
    'PushManager' in window &&
    'Notification' in window;

  useEffect(() => {
    const onPrompt = (e: Event) => {
      e.preventDefault();
      setInstallPrompt(e as BeforeInstallPromptEvent);
    };
    const onInstalled = () => {
      setInstallPrompt(null);
      setInstallDone(true);
    };
    window.addEventListener('beforeinstallprompt', onPrompt);
    window.addEventListener('appinstalled', onInstalled);
    return () => {
      window.removeEventListener('beforeinstallprompt', onPrompt);
      window.removeEventListener('appinstalled', onInstalled);
    };
  }, []);

  // Check existing browser PushSubscription on mount
  useEffect(() => {
    if (!pushSupported) return;
    navigator.serviceWorker.ready
      .then((reg) => reg.pushManager.getSubscription())
      .then((sub) => {
        if (sub) setSubscribedEndpoint(sub.endpoint);
      })
      .catch(() => {});
  }, [pushSupported]);

  const handleInstallPwa = async () => {
    if (!installPrompt) return;
    await installPrompt.prompt();
    const choice = await installPrompt.userChoice;
    if (choice.outcome === 'accepted') {
      setInstallDone(true);
    }
    setInstallPrompt(null);
  };

  const handleEnablePush = async (nextScope: 'county_only' | 'statewide_severe' = scope) => {
    setErrorMsg(null);
    setStatusMsg(null);
    if (!pushSupported) {
      setErrorMsg(
        isIos && !isStandalone
          ? 'On iPhone/iPad, tap Share -> Add to Home Screen first, then open Heeler Weather from that icon to enable alerts.'
          : 'This browser does not support Web Push notifications.'
      );
      return;
    }

    setBusy(true);
    try {
      const perm = await Notification.requestPermission();
      if (perm !== 'granted') {
        setErrorMsg('Notification permission was denied. Enable notifications for heelerwn.com in your browser/phone settings.');
        return;
      }

      const { public_key } = await api.pushVapidKey();
      const reg = await navigator.serviceWorker.ready;
      let sub = await reg.pushManager.getSubscription();
      if (!sub) {
        sub = await reg.pushManager.subscribe({
          userVisibleOnly: true,
          applicationServerKey: urlBase64ToUint8Array(public_key) as BufferSource,
        });
      }

      const json = sub.toJSON();
      if (!json.endpoint || !json.keys?.p256dh || !json.keys?.auth) {
        throw new Error('Browser returned an incomplete push subscription.');
      }

      const cleanCounty = cleanActiveCounty;
      await api.pushSubscribe({
        endpoint: json.endpoint,
        keys: { p256dh: json.keys.p256dh, auth: json.keys.auth },
        county: cleanCounty,
        state: stateCode,
        location_name: locationLabel,
        alert_scope: nextScope,
      });

      safeStorageSet('heeler_push_scope', nextScope);
      safeStorageSet('heeler_push_county', cleanCounty);
      safeStorageSet('heeler_push_location', locationLabel);
      setScope(nextScope);
      setSubscribedCounty(cleanCounty);
      setSubscribedLocation(locationLabel);
      setSubscribedEndpoint(json.endpoint);
      setStatusMsg(
        `Lock-screen severe weather alerts enabled for ${locationLabel} (${
          nextScope === 'statewide_severe' ? `All Arkansas Severe + ${cleanCounty} ${countyShort}` : `${cleanCounty} ${countyUnit}`
        }).`
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to enable push notifications.');
    } finally {
      setBusy(false);
    }
  };

  const handleDisablePush = async () => {
    setErrorMsg(null);
    setStatusMsg(null);
    setBusy(true);
    try {
      const reg = await navigator.serviceWorker.ready;
      const sub = await reg.pushManager.getSubscription();
      const ep = sub?.endpoint || subscribedEndpoint;
      if (ep) {
        await api.pushUnsubscribe(ep).catch(() => {});
      }
      if (sub) {
        await sub.unsubscribe().catch(() => {});
      }
      setSubscribedEndpoint(null);
      setSubscribedCounty(null);
      setSubscribedLocation(null);
      try {
        localStorage.removeItem('heeler_push_county');
        localStorage.removeItem('heeler_push_location');
      } catch {
        // ignore storage errors
      }
      setStatusMsg('Push notifications disabled for this device.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed to disable push notifications.');
    } finally {
      setBusy(false);
    }
  };

  const handleSendTest = async () => {
    if (!subscribedEndpoint) return;
    setErrorMsg(null);
    setStatusMsg(null);
    setBusy(true);
    try {
      await api.pushTest(subscribedEndpoint);
      setStatusMsg('Test alert sent! Watch for the notification banner on your device.');
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : 'Test push failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 shadow-sm space-y-5">
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
            <Smartphone className="w-4 h-4" /> Phone &amp; Tablet App · No App Store Needed (Free)
          </div>
          <h3 className="font-bold text-lg text-slate-900 dark:text-white mt-0.5">
            Add Heeler Weather to Your Phone Home Screen &amp; Enable Lock-Screen Alerts
          </h3>
          <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-300 mt-1 max-w-2xl leading-relaxed">
            Install Heeler Weather Network directly on your iPhone, iPad, or Android phone as a full-screen home-screen
            app icon — free, always up to date, and supports live NWS Tornado &amp; Severe Weather lock-screen
            notifications.
          </p>
        </div>

        {installPrompt && !installDone && (
          <button
            type="button"
            onClick={handleInstallPwa}
            className="shrink-0 inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white font-bold text-xs transition shadow-sm cursor-pointer"
          >
            <Download className="w-4 h-4" />
            Install App Now
          </button>
        )}
      </div>

      {/* Step-by-Step iOS & Android Home Screen Instructions */}
      <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-2'} gap-4 text-xs`}>
        {/* iPhone / iPad (iOS) */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-sm text-slate-900 dark:text-white">
              iPhone &amp; iPad (iOS · Safari)
            </span>
            <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-bold bg-slate-200 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
              iOS 16.4+
            </span>
          </div>
          <ol className="list-decimal pl-4 space-y-1.5 text-slate-600 dark:text-slate-300 leading-relaxed">
            <li>
              Open <span className="font-mono font-semibold text-slate-900 dark:text-white">https://heelerwn.com</span>{' '}
              in <strong>Safari</strong> <em>(must use Safari, not Chrome, to add the icon on iOS)</em>.
            </li>
            <li>
              Tap the <strong>Share</strong> button at the bottom of Safari <em>(the square with an upward arrow ↑)</em>.
            </li>
            <li>
              Scroll down the menu and tap <strong>Add to Home Screen</strong>.
            </li>
            <li>
              Make sure <strong>Open as Web App</strong> is switched <strong>ON</strong>{' '}
              <em>
                (required for full-screen app mode and lock-screen severe weather alerts — turning it off only saves a
                regular Safari bookmark without push notifications)
              </em>
              , confirm the name <strong>Heeler Weather</strong>, and tap <strong>Add</strong> in the top-right corner.
            </li>
            <li>
              Open <strong>Heeler Weather</strong> from your new Home Screen icon, then tap{' '}
              <strong>Enable Lock-Screen Alerts</strong> below to receive Tornado &amp; Severe Weather notifications!
            </li>
          </ol>
        </div>

        {/* Android */}
        <div className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 p-4 space-y-2.5">
          <div className="flex items-center justify-between gap-2">
            <span className="font-bold text-sm text-slate-900 dark:text-white">
              Android Phones &amp; Tablets (Chrome / Edge)
            </span>
            <span className="px-2 py-0.5 rounded-md text-[10px] font-mono font-bold bg-slate-200 dark:bg-slate-800 text-slate-700 dark:text-slate-300">
              Android
            </span>
          </div>
          <ol className="list-decimal pl-4 space-y-1.5 text-slate-600 dark:text-slate-300 leading-relaxed">
            <li>
              Open <span className="font-mono font-semibold text-slate-900 dark:text-white">https://heelerwn.com</span>{' '}
              in <strong>Chrome</strong> (or <strong>Edge</strong> / <strong>Brave</strong>).
            </li>
            <li>
              Tap the <strong>⋮ Menu</strong> button (three dots) in the top-right corner.
            </li>
            <li>
              Tap <strong>Add to Home screen</strong> → choose <strong>Install</strong>{' '}
              <em>(not &ldquo;Create shortcut&rdquo;)</em>, or tap <strong>Install app</strong> if shown, so it saves
              as a full-screen web app with lock-screen alerts.
            </li>
            <li>
              Confirm <strong>Install</strong> — the Heeler Weather icon is added to your Home Screen and app drawer.
            </li>
            <li>
              Tap <strong>Enable Lock-Screen Alerts</strong> below and tap <strong>Allow</strong> when Android asks for
              notification permission!
            </li>
          </ol>
        </div>
      </div>

      {/* Live Web Push Lock-Screen Severe Weather Notifications */}
      {!desktopApp && (
        <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/5 dark:bg-cyan-950/20 p-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <BellRing className="w-4 h-4 text-cyan-600 dark:text-cyan-400 shrink-0" />
              <h4 className="font-bold text-sm text-slate-900 dark:text-white">
                Lock-Screen Severe Weather Push Alerts (Free · 100% FOSS Web Push)
              </h4>
            </div>
            {subscribedEndpoint && (
              <span className="inline-flex items-center gap-1 px-2.5 py-0.5 rounded-full text-[11px] font-bold bg-emerald-500/15 text-emerald-700 dark:text-emerald-300 border border-emerald-500/30">
                <CheckCircle2 className="w-3.5 h-3.5" /> Active on This Device
              </span>
            )}
          </div>

          <p className="text-xs text-slate-600 dark:text-slate-300 leading-relaxed">
            Get instant push notifications from our self-hosted Rust server for Tornado, Severe Thunderstorm, Flash
            Flood, and Ice/Winter Storm Warnings — zero third-party ad networks or trackers. Currently monitoring:{' '}
            <strong className="text-slate-900 dark:text-white">
              {locationLabel} ({cleanActiveCounty} {countyShort}, {stateCode})
            </strong>
            .
          </p>

          {subscribedEndpoint &&
            subscribedCounty &&
            subscribedCounty.toLowerCase() !== cleanActiveCounty.toLowerCase() && (
              <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
                Push alerts on this device are currently registered for{' '}
                <strong>{subscribedLocation || subscribedCounty}</strong>. Tap{' '}
                <strong>Update {countyUnit} / Scope</strong> below to switch alerts to{' '}
                <strong>{locationLabel}</strong>.
              </div>
            )}

          {isIos && !isStandalone && (
            <div className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-900 dark:text-amber-200">
              <strong>iPhone / iPad Note:</strong> Apple requires adding Heeler Weather to your Home Screen with{' '}
              <strong>Open as Web App</strong> turned <strong>ON</strong> (steps 1–4 above), then opening the app from
              that icon before turning on push alerts.
            </div>
          )}

          {/* Alert Scope Picker */}
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <span className="font-semibold text-slate-600 dark:text-slate-400">Alert Scope:</span>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setScope('county_only');
                if (subscribedEndpoint) void handleEnablePush('county_only');
              }}
              className={`px-3 py-1.5 rounded-lg border font-semibold transition cursor-pointer ${
                scope === 'county_only'
                  ? 'bg-cyan-600 text-white border-cyan-600'
                  : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
              }`}
            >
              My {countyUnit} Only ({cleanActiveCounty} {countyShort})
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                setScope('statewide_severe');
                if (subscribedEndpoint) void handleEnablePush('statewide_severe');
              }}
              className={`px-3 py-1.5 rounded-lg border font-semibold transition cursor-pointer ${
                scope === 'statewide_severe'
                  ? 'bg-cyan-600 text-white border-cyan-600'
                  : 'bg-white dark:bg-slate-900 text-slate-700 dark:text-slate-300 border-slate-300 dark:border-slate-700'
              }`}
            >
              All Arkansas Severe + My {countyUnit}
            </button>
          </div>

          {/* Action Buttons */}
          <div className="flex flex-wrap items-center gap-2 pt-0.5">
            {!subscribedEndpoint ? (
              <button
                type="button"
                disabled={busy}
                onClick={() => handleEnablePush(scope)}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-bold text-xs transition shadow-sm cursor-pointer"
              >
                <BellRing className="w-4 h-4" />
                {busy ? 'Enabling...' : 'Enable Lock-Screen Alerts'}
              </button>
            ) : (
              <>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => handleEnablePush(scope)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-bold text-xs transition cursor-pointer"
                >
                  <BellRing className="w-3.5 h-3.5" />
                  Update {countyUnit} / Scope
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleSendTest}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-slate-300 dark:border-slate-700 bg-white dark:bg-slate-900 hover:border-cyan-500 text-slate-800 dark:text-slate-200 font-semibold text-xs transition cursor-pointer"
                >
                  <Send className="w-3.5 h-3.5 text-cyan-500" />
                  Send Test Alert
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={handleDisablePush}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl border border-rose-500/40 bg-rose-500/10 hover:bg-rose-500/20 text-rose-700 dark:text-rose-300 font-semibold text-xs transition cursor-pointer"
                >
                  <BellOff className="w-3.5 h-3.5" />
                  Disable Alerts
                </button>
              </>
            )}
          </div>

          {statusMsg && (
            <p className="text-xs font-medium text-emerald-700 dark:text-emerald-300">{statusMsg}</p>
          )}
          {errorMsg && (
            <p className="text-xs font-medium text-rose-700 dark:text-rose-300">{errorMsg}</p>
          )}
        </div>
      )}
    </section>
  );
}
