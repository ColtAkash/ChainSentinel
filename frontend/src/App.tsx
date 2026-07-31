import { useState } from 'react'
import { ApiError, getPrediction, getRandomHighRisk, getSubgraph } from './api'
import type { NodeRecord, Subgraph } from './api'
import { RiskCard } from './components/RiskCard'
import { SubgraphView } from './components/SubgraphView'
import { NeighbourTable } from './components/NeighbourTable'
import './App.css'

type LoadState = 'idle' | 'loading' | 'error'

function App() {
  const [identifier, setIdentifier] = useState('')
  const [numHops, setNumHops] = useState(2)
  const [maxNodes, setMaxNodes] = useState(60)

  const [record, setRecord] = useState<NodeRecord | null>(null)
  const [subgraph, setSubgraph] = useState<Subgraph | null>(null)
  const [state, setState] = useState<LoadState>('idle')
  const [errorMessage, setErrorMessage] = useState('')

  async function lookup(rawId: string) {
    const id = rawId.trim()
    if (!id) {
      setState('error')
      setErrorMessage('Enter a transaction id (Elliptic txId or node index).')
      return
    }

    setState('loading')
    setErrorMessage('')
    try {
      const [nodeRecord, sub] = await Promise.all([
        getPrediction(id),
        getSubgraph(id, numHops, maxNodes),
      ])
      setRecord(nodeRecord)
      setSubgraph(sub)
      setState('idle')
    } catch (err) {
      setRecord(null)
      setSubgraph(null)
      setState('error')
      setErrorMessage(err instanceof ApiError ? err.detail : 'Lookup failed.')
    }
  }

  async function pickRandomHighRisk() {
    setState('loading')
    setErrorMessage('')
    try {
      const nodeRecord = await getRandomHighRisk()
      setIdentifier(String(nodeRecord.tx_id))
      await lookup(String(nodeRecord.tx_id))
    } catch (err) {
      setState('error')
      setErrorMessage(err instanceof ApiError ? err.detail : 'Lookup failed.')
    }
  }

  return (
    <div className="page">
      <header className="page-header">
        <h1>ChainSentinel</h1>
        <p className="subtitle">Transaction risk lookup</p>
      </header>

      <form
        className="search-row"
        onSubmit={(e) => {
          e.preventDefault()
          lookup(identifier)
        }}
      >
        <input
          type="text"
          value={identifier}
          onChange={(e) => setIdentifier(e.target.value)}
          placeholder="Elliptic txId (e.g. 230425980) or node index (0–203768)"
          aria-label="Transaction ID"
        />
        <button type="submit" className="primary" disabled={state === 'loading'}>
          {state === 'loading' ? 'Looking up…' : 'Analyze'}
        </button>
        <button
          type="button"
          onClick={pickRandomHighRisk}
          disabled={state === 'loading'}
        >
          Random high-risk transaction
        </button>
      </form>

      <details className="options">
        <summary>Display options</summary>
        <div className="options-grid">
          <label>
            Neighbourhood hops
            <input
              type="range"
              min={1}
              max={3}
              step={1}
              value={numHops}
              onChange={(e) => setNumHops(Number(e.target.value))}
            />
            <span>{numHops}</span>
          </label>
          <label>
            Max transactions rendered
            <input
              type="range"
              min={10}
              max={150}
              step={10}
              value={maxNodes}
              onChange={(e) => setMaxNodes(Number(e.target.value))}
            />
            <span>{maxNodes}</span>
          </label>
        </div>
      </details>

      {state === 'error' && <p className="error-banner">{errorMessage}</p>}

      {record && subgraph && (
        <div className="results">
          <RiskCard record={record} statistics={subgraph.statistics} />
          <SubgraphView subgraph={subgraph} />
        </div>
      )}

      {subgraph && <NeighbourTable subgraph={subgraph} />}

      <footer className="page-footer">
        Scores are precomputed estimates — not evidence of criminal activity.{' '}
        <a href="/api/docs">API docs</a>
      </footer>
    </div>
  )
}

export default App
