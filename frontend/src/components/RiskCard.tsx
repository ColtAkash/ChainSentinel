import type { NodeRecord, SubgraphStatistics } from '../api'
import { RELIABILITY_META, riskBandLabel, riskColor } from '../riskBands'

interface Props {
  record: NodeRecord
  statistics: SubgraphStatistics
}

export function RiskCard({ record, statistics }: Props) {
  const reliability = RELIABILITY_META[record.reliability.level] ?? {
    icon: '⚪',
    label: record.reliability.level,
    tone: 'muted' as const,
  }
  const classification = record.illicit_probability >= record.threshold ? 'HIGH RISK' : 'LOW RISK'
  const truthLine =
    record.ground_truth === 'unknown'
      ? 'unknown — not labelled in the dataset'
      : record.ground_truth

  return (
    <div className="risk-card">
      <h2>Transaction {record.tx_id}</h2>

      <p className={`reliability-banner tone-${reliability.tone}`}>
        <span aria-hidden="true">{reliability.icon}</span> <strong>{reliability.label}</strong>
        {' — '}
        {record.reliability.reason}
      </p>

      <div className="risk-headline">
        <span
          className="risk-swatch"
          style={{ background: riskColor(record.illicit_probability) }}
          aria-hidden="true"
        />
        <span className="risk-value">{record.illicit_probability.toFixed(3)}</span>
        <span className="risk-band-label">{riskBandLabel(record.illicit_probability)}</span>
      </div>

      <dl className="fact-grid">
        <dt>Classification</dt>
        <dd>
          <strong>{classification}</strong>
        </dd>
        <dt>Decision threshold</dt>
        <dd>{record.threshold.toFixed(3)} (selected on validation, frozen)</dd>
        <dt>Node index</dt>
        <dd>{record.node_id}</dd>
        <dt>Time step</dt>
        <dd>{record.time_step}</dd>
        <dt>Evaluation split</dt>
        <dd>{record.split}</dd>
        <dt>Ground-truth label</dt>
        <dd>{truthLine}</dd>
        <dt>Scoring model</dt>
        <dd>{record.model}</dd>
      </dl>

      <h3>Local network context</h3>
      <ul className="context-list">
        <li>
          <strong>
            {statistics.n_one_hop_high_risk} of {statistics.n_one_hop}
          </strong>{' '}
          direct neighbours score above the threshold.
        </li>
        {statistics.mean_one_hop_risk !== null && (
          <li>
            Mean risk across direct neighbours: <strong>{statistics.mean_one_hop_risk.toFixed(3)}</strong>.
          </li>
        )}
        <li>
          The 2-hop neighbourhood adds <strong>{statistics.n_two_hop}</strong> transactions,{' '}
          <strong>{statistics.n_two_hop_high_risk}</strong> above threshold.
        </li>
        {statistics.n_known_illicit_neighbours > 0 && (
          <li>
            <strong>{statistics.n_known_illicit_neighbours}</strong> neighbour(s) carry a
            ground-truth illicit label.
          </li>
        )}
      </ul>
    </div>
  )
}
