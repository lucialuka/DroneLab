/** The window may only ever show the local engine or the bundled splash page. */
export function isAppUrl(url: string, engineUrl: string | null, splashUrl: string): boolean {
  if (url === splashUrl || url.startsWith(`${splashUrl}?`)) return true;
  if (!engineUrl) return false;
  try {
    return new URL(url).origin === new URL(engineUrl).origin;
  } catch {
    return false;
  }
}

/** Links that are safe to hand to the system browser. */
export function isExternalUrl(url: string): boolean {
  try {
    return ['https:', 'mailto:'].includes(new URL(url).protocol);
  } catch {
    return false;
  }
}
