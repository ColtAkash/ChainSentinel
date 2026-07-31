import { useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph2D, { type ForceGraphMethods, type NodeObject } from 'react-force-graph-2d'
import type { Subgraph } from '../api'
import { RISK_BANDS, riskColor } from '../riskBands'

interface Props {
  subgraph: Subgraph
}

interface GraphNode extends NodeObject {
  id: number
  tx_id: number
  risk: number
  isCenter: boolean
  groundTruth: 'illicit' | 'licit' | 'unknown'
  hop: number
}

// Ground truth is encoded by shape (drawn manually below), never by colour
// alone, matching app/visualization.py's TRUTH_MARKERS convention.
const TRUTH_SHAPE: Record<string, 'square' | 'circle' | 'triangle'> = {
  illicit: 'square',
  licit: 'circle',
  unknown: 'triangle',
}

export function SubgraphView({ subgraph }: Props) {
  const graphRef = useRef<ForceGraphMethods<GraphNode> | undefined>(undefined)
  const containerRef = useRef<HTMLDivElement>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })

  // react-force-graph-2d sizes its <canvas> from explicit width/height props,
  // not from CSS - without this it falls back to window dimensions, which
  // renders far larger than the panel and clips almost everything from view.
  useEffect(() => {
    const el = containerRef.current
    if (!el) return
    const observer = new ResizeObserver((entries) => {
      const { width, height } = entries[0].contentRect
      setSize({ width, height })
    })
    observer.observe(el)
    return () => observer.disconnect()
  }, [])

  const data = useMemo(() => {
    const nodes: GraphNode[] = subgraph.nodes.map((n) => ({
      id: n.node_id,
      tx_id: n.tx_id,
      risk: n.illicit_probability,
      isCenter: n.is_center,
      groundTruth: n.ground_truth,
      hop: n.hop,
    }))
    const links = subgraph.edges.map((e) => ({ source: e.source, target: e.target }))
    return { nodes, links }
  }, [subgraph])

  return (
    <div className="subgraph-panel">
      <div className="subgraph-caption">
        {subgraph.statistics.n_nodes} transactions shown ·{' '}
        {subgraph.statistics.n_one_hop_high_risk}/{subgraph.statistics.n_one_hop} direct
        neighbours above threshold {subgraph.threshold.toFixed(2)}
        {subgraph.truncated && ' · neighbourhood truncated for display'}
      </div>

      <div className="subgraph-canvas" ref={containerRef}>
        <ForceGraph2D<GraphNode>
          ref={graphRef}
          width={size.width || undefined}
          height={size.height || undefined}
          graphData={data}
          nodeId="id"
          nodeRelSize={5}
          linkColor={() => '#d5d4cd'}
          linkWidth={1.2}
          backgroundColor="#fcfcfb"
          cooldownTicks={120}
          d3VelocityDecay={0.35}
          // Generous padding: the centre node draws two text lines below it
          // that zoomToFit doesn't know about since it only sees node radii.
          onEngineStop={() => graphRef.current?.zoomToFit(400, 70)}
          nodeCanvasObject={(node, ctx) => {
            const n = node as GraphNode
            const radius = n.isCenter ? 10 : n.hop === 1 ? 6 : 4
            const color = riskColor(n.risk)
            const shape = TRUTH_SHAPE[n.groundTruth]

            ctx.fillStyle = color
            ctx.strokeStyle = n.isCenter ? '#0b0b0b' : '#ffffff'
            ctx.lineWidth = n.isCenter ? 2 : 1

            drawShape(ctx, shape, node.x ?? 0, node.y ?? 0, radius)
            ctx.fill()
            ctx.stroke()

            if (n.isCenter) {
              ctx.font = '600 4px sans-serif'
              ctx.fillStyle = '#0b0b0b'
              ctx.textAlign = 'center'
              ctx.fillText(`${n.tx_id}`, node.x ?? 0, (node.y ?? 0) + radius + 6)
              ctx.fillText(`risk ${n.risk.toFixed(2)}`, node.x ?? 0, (node.y ?? 0) + radius + 11)
            }
          }}
        />
      </div>

      <Legend />
    </div>
  )
}

function drawShape(
  ctx: CanvasRenderingContext2D,
  shape: 'square' | 'circle' | 'triangle',
  x: number,
  y: number,
  r: number,
) {
  ctx.beginPath()
  if (shape === 'circle') {
    ctx.arc(x, y, r, 0, 2 * Math.PI)
  } else if (shape === 'square') {
    ctx.rect(x - r, y - r, r * 2, r * 2)
  } else {
    ctx.moveTo(x, y - r)
    ctx.lineTo(x + r, y + r)
    ctx.lineTo(x - r, y + r)
    ctx.closePath()
  }
}

function Legend() {
  return (
    <div className="legend">
      <div className="legend-group">
        {RISK_BANDS.map((band) => (
          <span key={band.label} className="legend-item">
            <span className="legend-swatch" style={{ background: band.color }} />
            {band.label} (≥ {band.min.toFixed(2)})
          </span>
        ))}
      </div>
      <div className="legend-group">
        <span className="legend-item">
          <span className="legend-shape">■</span> Truth: illicit
        </span>
        <span className="legend-item">
          <span className="legend-shape">●</span> Truth: licit
        </span>
        <span className="legend-item">
          <span className="legend-shape">▲</span> Truth: unknown
        </span>
      </div>
    </div>
  )
}
