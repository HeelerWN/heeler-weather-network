import { RefreshCw } from 'lucide-react';

export type LoadingAccent = 'sky' | 'cyan' | 'rose' | 'indigo' | 'amber' | 'orange';

const ACCENT_STYLES: Record<
  LoadingAccent,
  {
    icon: string;
    halo: string;
    banner: string;
    bannerText: string;
  }
> = {
  sky: {
    icon: 'text-[#5b9ac0] dark:text-[#82b8d9]',
    halo: 'bg-[#5b9ac0]/12 border-[#5b9ac0]/25',
    banner: 'border-[#5b9ac0]/35 bg-[#5b9ac0]/10 dark:bg-[#5b9ac0]/15',
    bannerText: 'text-[#1f4e6b] dark:text-[#b7dbf0]',
  },
  cyan: {
    icon: 'text-cyan-600 dark:text-cyan-400',
    halo: 'bg-cyan-500/12 border-cyan-500/25',
    banner: 'border-cyan-500/35 bg-cyan-500/10 dark:bg-cyan-950/35',
    bannerText: 'text-cyan-900 dark:text-cyan-200',
  },
  rose: {
    icon: 'text-rose-600 dark:text-rose-400',
    halo: 'bg-rose-500/12 border-rose-500/25',
    banner: 'border-rose-500/35 bg-rose-500/10 dark:bg-rose-950/35',
    bannerText: 'text-rose-900 dark:text-rose-200',
  },
  indigo: {
    icon: 'text-indigo-600 dark:text-indigo-400',
    halo: 'bg-indigo-500/12 border-indigo-500/25',
    banner: 'border-indigo-500/35 bg-indigo-500/10 dark:bg-indigo-950/35',
    bannerText: 'text-indigo-900 dark:text-indigo-200',
  },
  amber: {
    icon: 'text-amber-600 dark:text-amber-400',
    halo: 'bg-amber-500/12 border-amber-500/25',
    banner: 'border-amber-500/40 bg-amber-500/10 dark:bg-amber-950/35',
    bannerText: 'text-amber-900 dark:text-amber-200',
  },
  orange: {
    icon: 'text-orange-600 dark:text-orange-400',
    halo: 'bg-orange-500/12 border-orange-500/25',
    banner: 'border-orange-500/35 bg-orange-500/10 dark:bg-orange-950/35',
    bannerText: 'text-orange-900 dark:text-orange-200',
  },
};

interface CardProps {
  title: string;
  detail?: string;
  accent?: LoadingAccent;
}

export function ForecastLoadingCard({ title, detail, accent = 'sky' }: CardProps) {
  const styles = ACCENT_STYLES[accent];
  return (
    <div
      role="status"
      aria-live="polite"
      className="rounded-2xl border border-[#e2dcd0] dark:border-[#2b2e35] bg-white dark:bg-[#1c1e22] px-6 py-12 sm:p-14 text-center space-y-3 shadow-sm"
    >
      <div
        className={`w-12 h-12 rounded-full border ${styles.halo} flex items-center justify-center mx-auto`}
      >
        <RefreshCw className={`w-6 h-6 ${styles.icon} animate-spin`} />
      </div>
      <p className="text-sm font-semibold text-[#3d3933] dark:text-[#e6e2da]">{title}</p>
      {detail && (
        <p className="text-xs text-[#6d665b] dark:text-[#98938a] max-w-lg mx-auto leading-relaxed">
          {detail}
        </p>
      )}
    </div>
  );
}

interface BannerProps {
  message: string;
  detail?: string;
  accent?: LoadingAccent;
}

export function ForecastUpdatingBanner({ message, detail, accent = 'sky' }: BannerProps) {
  const styles = ACCENT_STYLES[accent];
  return (
    <div
      role="status"
      aria-live="polite"
      className={`rounded-xl border ${styles.banner} px-3.5 py-2.5 flex items-center gap-2.5 text-xs shadow-sm`}
    >
      <RefreshCw className={`w-4 h-4 ${styles.icon} animate-spin shrink-0`} />
      <div className="min-w-0 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
        <span className={`font-semibold ${styles.bannerText}`}>{message}</span>
        {detail && (
          <span className="text-[11px] text-[#5e584e] dark:text-[#b4afa5]">{detail}</span>
        )}
      </div>
    </div>
  );
}
