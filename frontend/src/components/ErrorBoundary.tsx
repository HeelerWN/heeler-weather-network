import { Component, type ErrorInfo, type ReactNode } from 'react';

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: '' };
  private autoReloadTimer: number | null = null;

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error?.message || 'Unexpected display error' };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Heeler Weather UI boundary caught error:', error, info);
    // For transient chunk/module fetch errors (e.g. deploy rotation or brief LAN/proxy blip on wall tablets),
    // automatically reload after 15s so unattended tablets recover without manual intervention.
    const msg = (error?.message || '').toLowerCase();
    if (
      msg.includes('dynamically imported module') ||
      msg.includes('loading chunk') ||
      msg.includes('importing a module script failed')
    ) {
      if (this.autoReloadTimer !== null) {
        window.clearTimeout(this.autoReloadTimer);
      }
      this.autoReloadTimer = window.setTimeout(() => {
        window.location.reload();
      }, 15_000);
    }
  }

  componentWillUnmount() {
    if (this.autoReloadTimer !== null) {
      window.clearTimeout(this.autoReloadTimer);
      this.autoReloadTimer = null;
    }
  }

  render() {
    if (!this.state.hasError) {
      return this.props.children;
    }

    return (
      <div className="min-h-screen bg-slate-950 text-slate-100 flex items-center justify-center p-6">
        <div className="max-w-md w-full rounded-2xl border border-amber-500/40 bg-slate-900 p-6 space-y-4 shadow-xl">
          <h1 className="text-lg font-bold text-white">Heeler Weather Display Recovery</h1>
          <p className="text-sm text-slate-300 leading-relaxed">
            A display component encountered an unexpected error. Tap reload below to recover immediately.
          </p>
          <p className="text-xs font-mono text-amber-300 bg-slate-950 rounded-lg p-2.5 border border-slate-800 break-words">
            {this.state.message}
          </p>
          <div className="flex flex-wrap gap-2">
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: '' })}
              className="px-4 py-2 rounded-xl border border-cyan-500/50 bg-cyan-500/15 hover:bg-cyan-500/25 text-cyan-200 text-sm font-bold cursor-pointer"
            >
              Try Recovering View
            </button>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="px-4 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 text-white text-sm font-bold cursor-pointer"
            >
              Reload Page
            </button>
            <a
              href="https://www.weather.gov/"
              target="_blank"
              rel="noopener noreferrer"
              className="px-4 py-2 rounded-xl border border-slate-700 hover:border-amber-400 text-slate-200 text-sm font-semibold"
            >
              Official NWS Alerts ↗
            </a>
          </div>
          <p className="text-[11px] text-slate-400">
            For life-safety tornado, flash flood, or severe storm warnings, always follow official National Weather
            Service alerts and local emergency management.
          </p>
        </div>
      </div>
    );
  }
}
