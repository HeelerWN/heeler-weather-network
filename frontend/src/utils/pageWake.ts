import { useEffect, useRef, useState } from 'react';

/**
 * Tracks foreground tab visibility and increments `resumeTick` whenever the user
 * returns to the app — covering standard `visibilitychange`, iOS Safari/PWA
 * bfcache `pageshow`, window `focus`, and network `online` recovery.
 *
 * Debounces rapid bursts (e.g. `visibilitychange` + `focus` firing back-to-back)
 * so wake handlers run once cleanly without spamming requests.
 */
export function usePageWake(debounceMs = 1_500): {
  tabVisible: boolean;
  resumeTick: number;
} {
  const [tabVisible, setTabVisible] = useState<boolean>(
    typeof document !== 'undefined' ? !document.hidden : true
  );
  const [resumeTick, setResumeTick] = useState<number>(0);
  const lastWakeRef = useRef<number>(Date.now());

  useEffect(() => {
    if (typeof window === 'undefined' || typeof document === 'undefined') return;

    const triggerWake = () => {
      if (document.hidden) return;
      const now = Date.now();
      if (now - lastWakeRef.current < debounceMs) return;
      lastWakeRef.current = now;
      setResumeTick((n) => n + 1);
    };

    const onVisibility = () => {
      const visible = !document.hidden;
      setTabVisible(visible);
      if (visible) triggerWake();
    };

    const onPageShow = (ev: PageTransitionEvent) => {
      if (!document.hidden) {
        setTabVisible(true);
        if (ev.persisted) triggerWake();
      }
    };

    const onFocus = () => {
      if (!document.hidden) {
        setTabVisible(true);
        triggerWake();
      }
    };

    const onOnline = () => {
      if (!document.hidden) {
        setTabVisible(true);
        triggerWake();
      }
    };

    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('pageshow', onPageShow);
    window.addEventListener('focus', onFocus);
    window.addEventListener('online', onOnline);
    return () => {
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('pageshow', onPageShow);
      window.removeEventListener('focus', onFocus);
      window.removeEventListener('online', onOnline);
    };
  }, [debounceMs]);

  return { tabVisible, resumeTick };
}
