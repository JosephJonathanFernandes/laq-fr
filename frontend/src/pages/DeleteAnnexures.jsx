import { useState } from 'react'
import { getAnnexuresForLaq, deleteAnnexuresByLaq, deleteAnnexureByLabel } from '../services/api'
import './Validation.css'

function DeleteAnnexures() {
  const [laqNumber, setLaqNumber] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [success, setSuccess] = useState('')
  const [referencedLabels, setReferencedLabels] = useState([])
  const [annexureBlocks, setAnnexureBlocks] = useState([])

  const handleFetch = async (e) => {
    e?.preventDefault()
    setError('')
    setSuccess('')
    setLoading(true)
    try {
      const res = await getAnnexuresForLaq(laqNumber)
      setReferencedLabels(res.referenced_labels || [])
      setAnnexureBlocks(res.annexures || [])
      if (!res.annexures || res.annexures.length === 0) {
        setSuccess(`No annexures found for LAQ ${laqNumber}.`)
      }
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to fetch annexures.')
    } finally {
      setLoading(false)
    }
  }

  const handleDeleteAll = async () => {
    if (!laqNumber) return
    if (!confirm(`Delete ALL annexures for LAQ ${laqNumber}? This cannot be undone.`)) return
    setError('')
    setSuccess('')
    setLoading(true)
    try {
      const res = await deleteAnnexuresByLaq(laqNumber)
      setSuccess(res.message || 'Deleted all annexures.')
      // Refresh list
      await handleFetch()
    } catch (err) {
      setError(err?.response?.data?.detail || 'Failed to delete annexures.')
    } finally {
      setLoading(false)
    }
  }

  const handleDeleteLabel = async (label) => {
    if (!laqNumber || !label) return
    if (!confirm(`Delete annexure '${label}' for LAQ ${laqNumber}?`)) return
    setError('')
    setSuccess('')
    setLoading(true)
    try {
      const res = await deleteAnnexureByLabel(laqNumber, label)
      setSuccess(res.message || `Deleted annexure '${label}'.`)
      // Refresh list
      await handleFetch()
    } catch (err) {
      setError(err?.response?.data?.detail || `Failed to delete annexure '${label}'.`)
    } finally {
      setLoading(false)
    }
  }

  // Derive unique annexure labels summary from blocks
  const labelSummary = annexureBlocks.reduce((acc, block) => {
    const label = block.annexure_label || 'UNKNOWN'
    if (!acc[label]) {
      acc[label] = { label, count: 0, sheets: new Set(), referenced: false }
    }
    acc[label].count += (block.rows?.length || 0)
    if (block.sheet_name) acc[label].sheets.add(block.sheet_name)
    if (block.is_referenced) acc[label].referenced = true
    return acc
  }, {})

  const labels = Object.values(labelSummary).sort((a, b) => {
    // Referenced first, then alphabetical
    if (a.referenced !== b.referenced) return a.referenced ? -1 : 1
    return a.label.localeCompare(b.label)
  })

  return (
    <div className="validation-page">
      <h1>Delete Annexures</h1>
      <p>Input a LAQ number, review referenced annexures, and delete specific labels or all annexures for that LAQ.</p>

      <form className="validation-form" onSubmit={handleFetch}>
        <div className="form-row">
          <label>LAQ Number</label>
          <input
            type="text"
            placeholder="e.g., 123"
            value={laqNumber}
            onChange={(e) => setLaqNumber(e.target.value)}
          />
        </div>
        <div className="form-actions">
          <button type="submit" className="btn-primary" disabled={loading || !laqNumber}>Fetch Annexures</button>
          <button type="button" className="btn-danger" onClick={handleDeleteAll} disabled={loading || !laqNumber || annexureBlocks.length === 0}>Delete All</button>
        </div>
      </form>

      {loading && <div className="status">Loading...</div>}
      {error && <div className="status error">{error}</div>}
      {success && <div className="status success">{success}</div>}

      {referencedLabels.length > 0 && (
        <div className="referenced-section">
          <h2>Referenced Annexures</h2>
          <div className="tags">
            {referencedLabels.map((lbl) => (
              <span key={lbl} className="tag">{lbl}</span>
            ))}
          </div>
        </div>
      )}

      <div className="annexure-list">
        <h2>Annexure Labels</h2>
        {labels.length === 0 ? (
          <div className="empty">No annexures to display.</div>
        ) : (
          labels.map((item) => (
            <div key={item.label} className={`annexure-card ${item.referenced ? 'referenced' : ''}`}>
              <div className="annexure-card-header">
                <div>
                  <span className="annexure-label">Annexure {item.label}</span>
                  {item.referenced && <span className="badge">Referenced</span>}
                </div>
                <button className="btn-danger" onClick={() => handleDeleteLabel(item.label)} disabled={loading}>Delete</button>
              </div>
              <div className="annexure-card-body">
                <div className="annexure-meta">
                  <span>Sheets: {Array.from(item.sheets).join(', ') || 'N/A'}</span>
                  <span>Displayed rows: {item.count}</span>
                </div>
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export default DeleteAnnexures
