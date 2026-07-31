// Mirrors app/visualization.py RISK_BANDS exactly, so the React graph and the
// Gradio/matplotlib version (and any future output) agree on what a colour means.

export const RISK_BANDS: Array<{ min: number; label: string; color: string }> = [
  { min: 0.0, label: 'Very low', color: '#cde2fb' },
  { min: 0.25, label: 'Low', color: '#86b6ef' },
  { min: 0.5, label: 'Elevated', color: '#eda100' },
  { min: 0.75, label: 'High', color: '#ec835a' },
  { min: 0.9, label: 'Very high', color: '#d03b3b' },
]

export function riskColor(risk: number): string {
  let color = RISK_BANDS[0].color
  for (const band of RISK_BANDS) {
    if (risk >= band.min) color = band.color
  }
  return color
}

export function riskBandLabel(risk: number): string {
  let label = RISK_BANDS[0].label
  for (const band of RISK_BANDS) {
    if (risk >= band.min) label = band.label
  }
  return label
}

export const RELIABILITY_META: Record<
  string,
  { icon: string; label: string; tone: 'critical' | 'warning' | 'muted' }
> = {
  low: { icon: '\u{1F534}', label: 'Low reliability', tone: 'critical' },
  'selection-biased': { icon: '\u{1F7E1}', label: 'Selection-biased', tone: 'warning' },
  'in-sample': { icon: '\u{1F7E1}', label: 'In-sample', tone: 'warning' },
  unlabelled: { icon: '⚪', label: 'Unverifiable', tone: 'muted' },
}
