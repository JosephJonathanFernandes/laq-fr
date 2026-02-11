import { useState } from 'react'
import { HiDocumentText, HiUser, HiCalendar } from 'react-icons/hi'
import { chatWithLAQs } from '../services/api'
import './Chat.css'

function Chat() {
  const [query, setQuery] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    if (!query.trim()) return

    setLoading(true)
    try {
      const response = await chatWithLAQs(query)
      setResult(response)
    } catch (err) {
      console.error(err)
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
    <div className="chat-page">
      <form onSubmit={handleSubmit} className="chat-form">
        <textarea
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Enter an LAQ or policy-related query..."
        />
        <button type="submit" disabled={loading}>
          {loading ? 'Processing...' : 'Submit'}
        </button>
      </form>

      {result && (
        <div className="assistant-result">
          <h3>System Response</h3>
          <p className="answer-text">{result.answer}</p>

          {result.top_annexures && result.top_annexures.length > 0 && (
            <div className="top-annexures-section">
              <h4>Top Matching Annexures</h4>
              <div className="annexures-list">
                {result.top_annexures.map((annexure, idx) => (
                  <div key={idx} className="annexure-block">
                    {renderAnnexureTable(annexure)}
                  </div>
                ))}
              </div>
            </div>
          )}

          {result.sources && result.sources.length > 0 && (
            <div className="source-details">
              <h4>LAQ Details</h4>
              {(() => {
                const src = result.sources[0];
                return (
                  <div className="source-card">
                    <div className="source-header">
                      <div className="source-info">
                        <div className="source-laq">LAQ No: {src.metadata.laq_num}</div>
                        <div className="source-meta">
                          {src.metadata.minister && (
                            <span>
                              <HiUser /> {src.metadata.minister}
                            </span>
                          )}
                          {src.metadata.date && (
                            <span>
                              <HiCalendar /> {src.metadata.date}
                            </span>
                          )}
                        </div>
                      </div>
                    </div>
                    
                    <div className="source-q-a">
                      <div className="source-question">
                        <strong>Q:</strong> {src.question}
                      </div>
                      <div className="source-answer">
                        <strong>A:</strong> {src.answer}
                      </div>
                    </div>

                    {/* Display annexures if present */}
                    {src.annexures && src.annexures.length > 0 && (
                      <div className="source-annexures">
                        <div className="annexure-header">
                          <HiDocumentText />
                          <span>Linked Annexures for this LAQ ({src.annexures.length})</span>
                        </div>
                        {src.annexures.map((annexure, annexIdx) => (
                          <div key={annexIdx} className="annexure-item">
                            {renderAnnexureTable(annexure)}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                );
              })()}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

export default Chat