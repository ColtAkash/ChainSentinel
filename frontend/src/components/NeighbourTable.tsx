import type { Subgraph } from '../api'

interface Props {
  subgraph: Subgraph
  limit?: number
}

export function NeighbourTable({ subgraph, limit = 25 }: Props) {
  const rows = subgraph.nodes
    .filter((n) => !n.is_center)
    .sort((a, b) => b.illicit_probability - a.illicit_probability)
    .slice(0, limit)

  if (rows.length === 0) return null

  return (
    <div className="neighbour-table-wrap">
      <h3>Neighbouring transactions (highest risk first)</h3>
      <table className="neighbour-table">
        <thead>
          <tr>
            <th>txId</th>
            <th>Hop</th>
            <th>Risk</th>
            <th>Predicted</th>
            <th>Ground truth</th>
            <th>Time step</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((n) => (
            <tr key={n.node_id}>
              <td>{n.tx_id}</td>
              <td>{n.hop}</td>
              <td>{n.illicit_probability.toFixed(4)}</td>
              <td>{n.predicted_class}</td>
              <td>{n.ground_truth}</td>
              <td>{n.time_step}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}
