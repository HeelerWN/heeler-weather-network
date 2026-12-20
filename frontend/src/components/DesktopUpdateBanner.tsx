import React, { useState } from 'react';
import { ChevronDown, ChevronUp, Download, Sparkles, X } from 'lucide-react';

export interface DesktopUpdateInfo {
  current_version: string;
  latest_version: string;
  update_available: boolean;
  release_title: string;
  summary_bullets: string[];
  download_url: string;
}

interface DesktopUpdateBannerProps {
  update: DesktopUpdateInfo;
  onDownload: () => void;
  onDismiss: () => void;
}

export const DesktopUpdateBanner: React.FC<DesktopUpdateBannerProps> = ({
  update,
  onDownload,
  onDismiss,
}) => {
  const [expanded, setExpanded] = useState(false);

  return (
    <div
      role="status"
      aria-live="polite"
      className="border-b border-[#d4e1ea] dark:border-[#2a3b47] bg-[#eef5fa] dark:bg-[#162129] text-[#1f2933] dark:text-[#e6eef4] transition-all"
    >
      <div className="max-w-[1520px] mx-auto px-4 py-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0 text-xs sm:text-sm">
            <Sparkles className="w-4 h-4 text-[#2c6e91] dark:text-[#82b8d9] shrink-0" />
            <span className="font-semibold text-[#1f1d1a] dark:text-[#f5f2eb]">
              App update available (v{update.latest_version})
            </span>
            <span className="hidden sm:inline text-xs text-[#5e6a73] dark:text-[#96a6b3]">
              · Installed: v{update.current_version}
            </span>
          </div>

          <div className="flex items-center gap-1.5 shrink-0">
            {update.summary_bullets.length > 0 && (
              <button
                type="button"
                onClick={() => setExpanded((v) => !v)}
                aria-expanded={expanded}
                className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold border border-[#c3d5e2] dark:border-[#344957] bg-white/80 dark:bg-[#1d2b35] text-[#245773] dark:text-[#a6d1ea] hover:bg-white dark:hover:bg-[#233542] transition cursor-pointer"
              >
                <span>{expanded ? 'Hide changes' : 'See changes'}</span>
                {expanded ? (
                  <ChevronUp className="w-3.5 h-3.5" />
                ) : (
                  <ChevronDown className="w-3.5 h-3.5" />
                )}
              </button>
            )}

            <button
              type="button"
              onClick={onDownload}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg text-xs font-semibold bg-[#2c6e91] hover:bg-[#245a77] text-white shadow-sm transition cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download</span>
            </button>

            <button
              type="button"
              onClick={onDismiss}
              aria-label="Dismiss update notice"
              title="Dismiss for now"
              className="p-1 rounded-lg text-[#5e6a73] dark:text-[#96a6b3] hover:text-[#1f1d1a] dark:hover:text-white hover:bg-black/5 dark:hover:bg-white/10 transition cursor-pointer"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {expanded && update.summary_bullets.length > 0 && (
          <div className="mt-2 pt-2 border-t border-[#d4e1ea] dark:border-[#2a3b47] text-xs text-[#3b4750] dark:text-[#c7d4de]">
            <p className="font-semibold text-[#1f1d1a] dark:text-[#eef3f7] mb-1">
              What&apos;s in v{update.latest_version}:
            </p>
            <ul className="list-disc pl-4 space-y-0.5 leading-relaxed">
              {update.summary_bullets.slice(0, 3).map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
            <p className="mt-1.5 text-[11px] text-[#60707c] dark:text-[#8ea1b0]">
              Live forecasts always stay current automatically — downloading updates the desktop app interface and tray features.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
