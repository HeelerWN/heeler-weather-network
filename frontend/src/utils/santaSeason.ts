/** Returns true every year from December 23 through December 26 (Arkansas Central Time). */
export function isSantaTrackerSeason(now: Date = new Date()): boolean {
  try {
    const parts = new Intl.DateTimeFormat('en-US', {
      timeZone: 'America/Chicago',
      month: 'numeric',
      day: 'numeric',
    }).formatToParts(now);
    const month = Number(parts.find((p) => p.type === 'month')?.value ?? '0');
    const day = Number(parts.find((p) => p.type === 'day')?.value ?? '0');
    return month === 12 && day >= 23 && day <= 26;
  } catch {
    return now.getMonth() === 11 && now.getDate() >= 23 && now.getDate() <= 26;
  }
}
