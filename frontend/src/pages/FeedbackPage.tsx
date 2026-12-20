import { useEffect, useState } from 'react';
import {
  Bug,
  CheckCircle2,
  ExternalLink,
  Lightbulb,
  Mail,
  MapPin,
  MessageSquarePlus,
  Radio,
  Send,
  Target,
} from 'lucide-react';
import { api } from '../api';
import { isTauriDesktop } from '../desktop';
import type { ViewMode } from '../types';

interface Props {
  defaultLocation: string;
  viewMode: ViewMode;
}

type FeedbackCategory = 'suggestion' | 'forecast_accuracy' | 'radar_map' | 'bug' | 'general';

const CATEGORIES: {
  id: FeedbackCategory;
  label: string;
  hint: string;
  icon: React.ReactNode;
}[] = [
  {
    id: 'suggestion',
    label: 'Feature Suggestion',
    hint: 'Ideas for new maps, data layers, alerts, or layout improvements',
    icon: <Lightbulb className="w-4 h-4 text-amber-500" />,
  },
  {
    id: 'forecast_accuracy',
    label: 'Forecast Accuracy',
    hint: 'Report how our temperature, rain, or storm timing compared to what happened',
    icon: <Target className="w-4 h-4 text-emerald-500" />,
  },
  {
    id: 'radar_map',
    label: 'Radar / Map Issue',
    hint: 'NEXRAD tilts, Dual Radar, county lines, or river gauge overlays',
    icon: <Radio className="w-4 h-4 text-cyan-500" />,
  },
  {
    id: 'bug',
    label: 'Bug Report',
    hint: 'Something broken or behaving unexpectedly on web or desktop',
    icon: <Bug className="w-4 h-4 text-rose-500" />,
  },
  {
    id: 'general',
    label: 'General Feedback',
    hint: 'Questions, comments, or general thoughts about Heeler Weather Network',
    icon: <MessageSquarePlus className="w-4 h-4 text-violet-500" />,
  },
];

export function FeedbackPage({ defaultLocation, viewMode }: Props) {
  const isPhone = viewMode === 'phone';
  const [category, setCategory] = useState<FeedbackCategory>('suggestion');
  const [name, setName] = useState('');
  const [contact, setContact] = useState('');
  const [location, setLocation] = useState(defaultLocation);
  const [locationTouched, setLocationTouched] = useState(false);

  useEffect(() => {
    if (!locationTouched) setLocation(defaultLocation);
  }, [defaultLocation, locationTouched]);
  const [message, setMessage] = useState('');
  const [website, setWebsite] = useState(''); // Invisible honeypot field
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [receipt, setReceipt] = useState<{ id: number; received_at: string } | null>(null);

  const activeCategory = CATEGORIES.find((c) => c.id === category) ?? CATEGORIES[0];

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const trimmed = message.trim();
    if (trimmed.length < 5) {
      setError('Please write at least a few words so we know how to help.');
      return;
    }

    setSubmitting(true);
    try {
      const res = await api.submitFeedback({
        category,
        name: name.trim() || undefined,
        contact: contact.trim() || undefined,
        location: location.trim() || defaultLocation,
        message: trimmed,
        client_app: isTauriDesktop() ? 'desktop' : 'web',
        website: website || undefined,
      });
      setReceipt({ id: res.id, received_at: res.received_at });
      setMessage('');
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : 'Could not send feedback right now. Please try again or email admin@heelerwn.com.'
      );
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      {/* Intro Banner */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 sm:p-8 shadow-sm">
        <p className="text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
          Community Input
        </p>
        <h1 className="text-2xl sm:text-3xl font-extrabold text-slate-900 dark:text-white mt-1">
          Suggestions &amp; Feedback
        </h1>
        <p className="text-sm text-slate-600 dark:text-slate-300 mt-2 leading-relaxed">
          Heeler Weather Network is built for Arkansas and surrounding border communities. Share ideas for new tools,
          let us know how a forecast verified in your hometown, or report a radar or app bug — every note goes
          straight to the developer.
        </p>
      </section>

      {/* Main Feedback Form */}
      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-6 sm:p-8 shadow-sm">
        {receipt ? (
          <div role="status" className="rounded-xl border border-emerald-500/35 bg-emerald-500/10 p-6 text-center space-y-3">
            <CheckCircle2 className="w-10 h-10 text-emerald-500 mx-auto" />
            <h2 className="text-xl font-bold text-slate-900 dark:text-white">
              Thank you — your feedback was received!
            </h2>
            <p className="text-sm text-slate-600 dark:text-slate-300 max-w-lg mx-auto">
              Reference <span className="font-mono font-bold">#{receipt.id}</span> logged at{' '}
              {new Date(receipt.received_at).toLocaleString()}. We appreciate you helping improve Heeler Weather
              Network.
            </p>
            <div className="pt-2">
              <button
                type="button"
                onClick={() => setReceipt(null)}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold transition cursor-pointer"
              >
                <MessageSquarePlus className="w-4 h-4" />
                Send Another Suggestion
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handleSubmit} className="space-y-5">
            {/* Category Selector */}
            <div>
              <label className="block text-xs font-bold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-2">
                What is this about?
              </label>
              <div className={`grid ${isPhone ? 'grid-cols-2' : 'grid-cols-2 sm:grid-cols-5'} gap-2`}>
                {CATEGORIES.map((c) => {
                  const active = category === c.id;
                  return (
                    <button
                      key={c.id}
                      type="button"
                      onClick={() => setCategory(c.id)}
                      className={`flex flex-col items-start gap-1.5 rounded-xl border p-3 text-left transition cursor-pointer ${
                        active
                          ? 'border-cyan-500 bg-cyan-500/10 text-slate-900 dark:text-white ring-1 ring-cyan-500/40'
                          : 'border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950/60 text-slate-600 dark:text-slate-300 hover:border-slate-400 dark:hover:border-slate-600'
                      }`}
                    >
                      {c.icon}
                      <span className="text-xs font-bold leading-tight">{c.label}</span>
                    </button>
                  );
                })}
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400 mt-2">{activeCategory.hint}</p>
            </div>

            {/* Optional Context Fields */}
            <div className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-3'} gap-4`}>
              <div>
                <label
                  htmlFor="fb-name"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1"
                >
                  Your Name <span className="text-slate-400 font-normal">(optional)</span>
                </label>
                <input
                  id="fb-name"
                  type="text"
                  maxLength={80}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="e.g., Jordan"
                  className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label
                  htmlFor="fb-contact"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1"
                >
                  Email for Reply <span className="text-slate-400 font-normal">(optional)</span>
                </label>
                <input
                  id="fb-contact"
                  type="email"
                  maxLength={120}
                  value={contact}
                  onChange={(e) => setContact(e.target.value)}
                  placeholder="you@example.com"
                  className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:border-cyan-500"
                />
              </div>

              <div>
                <label
                  htmlFor="fb-location"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-300 mb-1"
                >
                  <span className="inline-flex items-center gap-1">
                    <MapPin className="w-3.5 h-3.5 text-cyan-500" /> Town / County
                  </span>
                </label>
                <input
                  id="fb-location"
                  type="text"
                  maxLength={80}
                  value={location}
                  onChange={(e) => {
                    setLocationTouched(true);
                    setLocation(e.target.value);
                  }}
                  placeholder="e.g., Beebe, AR"
                  className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-sm text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:border-cyan-500"
                />
              </div>
            </div>

            {/* Invisible Anti-Bot Honeypot */}
            <div className="hidden" aria-hidden="true">
              <label htmlFor="fb-website">Leave blank</label>
              <input
                id="fb-website"
                type="text"
                tabIndex={-1}
                autoComplete="off"
                value={website}
                onChange={(e) => setWebsite(e.target.value)}
              />
            </div>

            {/* Message Textarea */}
            <div>
              <div className="flex items-center justify-between mb-1">
                <label
                  htmlFor="fb-message"
                  className="block text-xs font-semibold text-slate-700 dark:text-slate-300"
                >
                  Your Suggestion or Feedback <span className="text-rose-500">*</span>
                </label>
                <span className="text-[11px] font-mono text-slate-400">
                  {message.trim().length < 5 ? 'Min 5 chars · ' : ''}
                  {message.length} / 2500
                </span>
              </div>
              <textarea
                id="fb-message"
                required
                rows={5}
                maxLength={2500}
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                placeholder="Tell us what you'd like to see improved, a feature idea, or a local weather/radar observation..."
                className="w-full rounded-xl border border-slate-300 dark:border-slate-700 bg-slate-50 dark:bg-slate-950 px-3.5 py-2.5 text-sm text-slate-900 dark:text-white placeholder:text-slate-400 focus:outline-none focus:border-cyan-500 leading-relaxed"
              />
            </div>

            {error && (
              <div role="alert" className="rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-2.5 text-xs font-medium text-rose-700 dark:text-rose-300">
                {error}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                No account needed. Submissions are saved privately on Heeler Weather Network's self-hosted server.
              </p>
              <button
                type="submit"
                disabled={submitting || message.trim().length < 5}
                className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white font-bold text-sm transition shadow-sm cursor-pointer disabled:cursor-not-allowed"
              >
                <Send className="w-4 h-4" />
                {submitting ? 'Sending...' : 'Submit Feedback'}
              </button>
            </div>
          </form>
        )}
      </section>

      {/* Direct Email & GitHub Alternatives */}
      <section className={`grid ${isPhone ? 'grid-cols-1' : 'grid-cols-1 sm:grid-cols-2'} gap-4`}>
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-5 shadow-sm flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-cyan-600 dark:text-cyan-400">
              <Mail className="w-4 h-4" /> Direct Email
            </div>
            <h2 className="font-bold text-base text-slate-900 dark:text-white mt-1">Email the Weather Desk</h2>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-1 leading-relaxed">
              Want to attach radar screenshots or reach out directly? Send an email anytime.
            </p>
          </div>
          <a
            href="mailto:admin@heelerwn.com?subject=Heeler%20Weather%20Network%20Feedback"
            className="inline-flex items-center gap-1.5 text-xs font-bold text-cyan-700 dark:text-cyan-400 hover:underline font-mono"
          >
            admin@heelerwn.com
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>

        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 p-5 shadow-sm flex flex-col justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 text-xs font-bold uppercase tracking-wider text-violet-600 dark:text-violet-400">
              <Bug className="w-4 h-4" /> Open-Source Issue Tracker
            </div>
            <h2 className="font-bold text-base text-slate-900 dark:text-white mt-1">GitHub Issues &amp; Roadmap</h2>
            <p className="text-xs text-slate-600 dark:text-slate-400 mt-1 leading-relaxed">
              Track public feature requests, desktop app updates, or file technical bug reports on GitHub.
            </p>
          </div>
          <a
            href="https://github.com/HeelerWN/heeler-weather-network/issues"
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1.5 text-xs font-bold text-cyan-700 dark:text-cyan-400 hover:underline"
          >
            github.com/HeelerWN/heeler-weather-network/issues
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </div>
      </section>
    </div>
  );
}
