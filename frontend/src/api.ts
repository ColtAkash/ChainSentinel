// Typed client for the ChainSentinel FastAPI backend. Shapes match the actual
// JSON returned by app/api.py + app/inference.py (see /api/docs for the
// canonical OpenAPI schema).

export type ReliabilityLevel = 'low' | 'selection-biased' | 'in-sample' | 'unlabelled'

export interface Reliability {
  level: ReliabilityLevel
  reason: string
  measured_pr_auc: number | null
}

export interface NodeRecord {
  node_id: number
  tx_id: number
  time_step: number
  illicit_probability: number
  predicted_class: 'illicit' | 'licit'
  ground_truth: 'illicit' | 'licit' | 'unknown'
  split: 'train' | 'val' | 'test' | 'unlabelled'
  reliability: Reliability
  threshold: number
  model: string
}

export interface SubgraphNode extends Omit<NodeRecord, 'threshold' | 'model'> {
  hop: number
  is_center: boolean
}

export interface SubgraphEdge {
  source: number
  target: number
}

export interface SubgraphStatistics {
  n_nodes: number
  n_one_hop: number
  n_one_hop_high_risk: number
  n_two_hop: number
  n_two_hop_high_risk: number
  mean_one_hop_risk: number | null
  n_known_illicit_neighbours: number
}

export interface Subgraph {
  node_id: number
  num_hops: number
  nodes: SubgraphNode[]
  edges: SubgraphEdge[]
  truncated: boolean
  statistics: SubgraphStatistics
  threshold: number
  model: string
}

export interface WindowPerformance {
  pr_auc: number
  f1: number
  note: string
  random_baseline_pr_auc?: number
}

export interface Meta {
  serving_model: string
  threshold: number
  threshold_policy: Record<string, unknown>
  available_models: string[]
  num_nodes: number
  num_edges: number
  temporal_split: { train: [number, number]; val: [number, number]; test: [number, number] }
  inference: string
  measured_performance: {
    validation_35_42: WindowPerformance
    test_43_49: WindowPerformance
  }
}

export class ApiError extends Error {
  status: number
  detail: string

  constructor(status: number, detail: string) {
    super(detail)
    this.status = status
    this.detail = detail
  }
}

// FastAPI's own request validation (e.g. a path param that fails int parsing)
// returns `detail` as an array of Pydantic error objects, not a string. Our own
// HTTPException calls (e.g. "Unknown model X") always pass a plain string. Both
// shapes have to be normalised to one message, or the array form renders as
// "[object Object]" or fails silently depending on how it's used downstream.
function normalizeDetail(detail: unknown, fallback: string): string {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    return detail
      .map((item) => (item && typeof item === 'object' && 'msg' in item ? String(item.msg) : String(item)))
      .join('; ')
  }
  return fallback
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url)
  if (!response.ok) {
    let detail = response.statusText
    try {
      const body = await response.json()
      detail = normalizeDetail(body.detail, detail)
    } catch {
      // response body wasn't JSON; fall back to statusText
    }
    throw new ApiError(response.status, detail)
  }
  return response.json() as Promise<T>
}

export function getMeta(): Promise<Meta> {
  return getJson<Meta>('/api/meta')
}

export function getPrediction(identifier: string): Promise<NodeRecord> {
  return getJson<NodeRecord>(`/api/predict/${encodeURIComponent(identifier)}`)
}

export function getSubgraph(
  identifier: string,
  numHops: number,
  maxNodes: number,
): Promise<Subgraph> {
  const params = new URLSearchParams({
    num_hops: String(numHops),
    max_nodes: String(maxNodes),
  })
  return getJson<Subgraph>(`/api/subgraph/${encodeURIComponent(identifier)}?${params}`)
}

export function getRandomHighRisk(): Promise<NodeRecord> {
  return getJson<NodeRecord>('/api/random_high_risk')
}
