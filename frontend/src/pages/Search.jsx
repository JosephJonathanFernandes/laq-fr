import { useState } from 'react'
import { HiSearch, HiExclamation, HiUser, HiCalendar, HiTag, HiDocumentText } from 'react-icons/hi'
import { searchLAQs } from '../services/api'
import './Search.css'

function Search() {
  const [query, setQuery] = useState('')
  const [results, setResults] = useState([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const handleSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    setError(null)

    try {
      const data = await searchLAQs(query)
      setResults(data.results)
    } catch (err) {
      setError(err.message || 'Search failed')
      console.error('Search error:', err)
    } finally {
      setLoading(false)
    }
  }

  // Helper function to render annexure table
  const renderAnnexureTable = (annexure) => {
    if (!annexure.rows || !annexure.columns) return null
    
    const rowCount = annexure.rows.length
    const totalRows = annexure.total_rows || rowCount
    const isReferenced = annexure.is_referenced
    
    return (
      <div className={`annexure-table-wrapper ${isReferenced ? 'referenced' : ''}`}>
        <div className="annexure-table-info">
          <strong>{annexure.annexure_label || annexure.annexure_id}</strong>
          {isReferenced && <span className="referenced-badge">Referenced in LAQ</span>}
          {annexure.sheet_name && <span> - Sheet: {annexure.sheet_name}</span>}
          {annexure.financial_year && <span> - FY: {annexure.financial_year}</span>}
          {annexure.department && <span> - Dept: {annexure.department}</span>}
          {annexure.laq_num && <span> - LAQ: {annexure.laq_num}</span>}
        </div>
        <div className="annexure-row-info">
          Showing {rowCount} row{rowCount !== 1 ? 's' : ''}
          {annexure.row_range && ` (Row ${annexure.row_range[0]} to ${annexure.row_range[1]})`}
          {annexure.has_more && ` - ${totalRows - rowCount} more available`}
        </div>
        <div className="annexure-table-container">
          <table className="annexure-table">
            <thead>
              <tr>
                {annexure.columns.map((col, idx) => (
                  <th key={idx}>{col}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {annexure.rows.map((row, rowIdx) => (
                <tr key={rowIdx}>
                  {annexure.columns.map((col, colIdx) => (
                    <td key={colIdx}>{row[col] || ''}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    )
  }

  return (
    <div className="search-page">
      <form onSubmit={handleSearch} className="search-form">
        <input
          type="text"
          className="search-input"
          placeholder="Search LAQs..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
        />
        <button type="submit" className="search-button" disabled={loading}>
          <HiSearch />
          <span>{loading ? 'Searching...' : 'Search'}</span>
        </button>
      </form>

      {error && (
        <div className="error-message">
          <HiExclamation />
          <span>{error}</span>
        </div>
      )}

      {results.length > 0 && (
        <div className="results-container">
          <div className="results-header">
            <h2>Found {results.length} results</h2>
          </div>

          <div className="results-list">
            {results.map((result, index) => (
              <div key={index} className="result-card">
                <div className="result-score">
                  {result.similarity_score.toFixed(1)}%
                </div>
                <div className="result-content">
                  <div className="result-question">
                    <strong>Q:</strong> {result.question}
                  </div>
                  <div className="result-answer">
                    <strong>A:</strong> {result.answer}
                  </div>
                  <div className="result-metadata">
                    <span>
                      <HiTag />
                      LAQ: {result.metadata.laq_num}
                    </span>
                    <span>
                      <HiUser />
                      Minister: {result.metadata.minister}
                    </span>
                    <span>
                      <HiCalendar />
                      Date: {result.metadata.date}
                    </span>
                  </div>

                  {/* Display annexure content if present */}
                  {result.annexures && result.annexures.length > 0 && (
                    <div className="result-annexures">
                      <div className="annexure-header">
                        <HiDocumentText />
                        <span>Linked Annexures ({result.annexures.length})</span>
                      </div>
                      {result.annexures.map((annexure, annexIdx) => (
                        <div key={annexIdx} className="annexure-item">
                          {renderAnnexureTable(annexure)}
                        </div>
                      ))}
                    </div>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}

export default Search
