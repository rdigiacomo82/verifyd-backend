// Match first-party product routes only. Never infer the app from a query, token or a page heading.
export const names = Object.freeze({
  circle: 'Circle', therapy: 'Therapy', safety: 'Safety', classroom: 'Classroom',
  docs: 'Docs', video: 'Video & file verification', 'group-video': 'Group video calls',
  lens: 'Lens', 'trust-mail': 'Trust Mail', 'trust-message': 'Trust Message',
  'trust-desk': 'Trust Desk', 'mail-shield': 'Mail Shield', 'trust-tools': 'Trust Tools',
})
const aliases = new Map(Object.entries({
  voice:'circle', trustvoice:'circle', 'trust-voice':'circle', 'trust-voice-beta':'circle',
  crisis:'safety', 'safety-button':'safety', safetybutton:'safety',
  groupvideo:'group-video', upload:'video', app:'video', verification:'video', vault:'video',
  trustmail:'trust-mail', trustmessage:'trust-message', trustdesk:'trust-desk',
  mailshield:'mail-shield', trusttools:'trust-tools',
}))
const routeTable = [
  ['classroom', /^\/(?:voice\/)?classroom$/],
  ['circle', /^\/(?:circle|trust-voice-beta|voice(?:\/(?:access|help|install|social-compose))?)$/],
  ['safety', /^\/(?:crisis|safety-?button|safety(?:\/(?:student|district(?:\/setup)?))?)$/],
  ['therapy', /^\/therapy(?:\/(?:login|sign-in))?$/],
  ['docs', /^\/docs(?:\/(?:certify|bulk|verify|documents|certificate\/[^/]+))?$/],
  ['video', /^\/(?:app|upload|verify|verify-video|certification|evidence|scoring-explainer|verify-certificate(?:\/[^/]+)?|vault|tools(?:\/(?:ai-video-detector|ai-image-detector|audio-deepfake-detector|sha256-file-checker|c2pa-checker))?)$/],
  ['group-video', /^\/video$/],
  ['lens', /^\/lens(?:\/(?:checkout|success|support))?$/],
  ['trust-mail', /^\/(?:(?:trust-tools\/)?trust-mail(?:\/simple)?|trustmail)$/],
  ['trust-message', /^\/(?:trust-tools\/)?trust-message(?:\/simple)?$/],
  ['trust-desk', /^\/trust-desk(?:\/intake)?$/],
  ['mail-shield', /^\/mail-shield(?:-help|-support)?$/],
  ['trust-tools', /^\/trust-tools$/],
]
export function appForPath(pathname) {
  if (typeof pathname !== 'string') return null
  let path
  try { path = decodeURIComponent(pathname).toLowerCase().replace(/\/+$/, '') }
  catch { return null }
  if (path.split('/').some(p => ['.', '..', 'handle'].includes(p)) || /[%\\?#]/.test(path)) return null
  const product = path.match(/^\/apps\/(circle|therapy|classroom|safety|docs|video)$/)
  if (product) return product[1]
  return routeTable.find(([, pattern]) => pattern.test(path))?.[0] ?? null
}

export function resolveApp(location, hint) {
  const app = appForPath(location.pathname)
  const requested = typeof hint === 'string' ? hint.trim().toLowerCase().replace(/^verifyd[ -]/, '').replaceAll(' ', '-') : ''
  const key = aliases.get(requested) ?? (requested.startsWith('/') ? appForPath(requested) : requested)
  // An explicit hint can narrow the current route, never redirect help to a different app.
  if (app && (!requested || key === app || (app === 'group-video' && key === 'video'))) return app
  if (!app && (location.pathname === '/' || location.pathname === '/index.html') &&
      location.hostname === 'localhost' && Object.hasOwnProperty.call(names, key)) return key
  return null
}
