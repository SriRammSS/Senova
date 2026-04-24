import { useState, useEffect } from 'react'
import { createPortal } from 'react-dom'

export default function FrameThumbnail({ frame, small }) {
  const [open, setOpen] = useState(false)

  const timeAgo = frame.timestamp ? formatTimeAgo(frame.timestamp) : null

  // Close on Escape key
  useEffect(() => {
    if (!open) return
    function onKey(e) { if (e.key === 'Escape') setOpen(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open])

  return (
    <>
      {/* ── Thumbnail in the chat bubble ─────────────────── */}
      <div
        className={`frame-thumb ${small ? 'small' : ''}`}
        onClick={() => setOpen(true)}
        title="Click to view full image"
      >
        <img src={frame.image_url} alt="Matched frame" loading="lazy" />
        {timeAgo && <span className="frame-time">{timeAgo}</span>}
        <span className="frame-thumb-hint">Tap to expand</span>
      </div>

      {/* ── Lightbox — rendered on document.body ──────────── */}
      {open && createPortal(
        <div
          className="lightbox-backdrop"
          onClick={() => setOpen(false)}
        >
          <div
            className="lightbox-box"
            onClick={e => e.stopPropagation()}
          >
            <button
              className="lightbox-close"
              onClick={() => setOpen(false)}
              aria-label="Close"
            >
              ✕
            </button>
            <img
              className="lightbox-img"
              src={frame.image_url}
              alt="Full frame"
            />
            {timeAgo && (
              <p className="lightbox-caption">Captured {timeAgo}</p>
            )}
          </div>
        </div>,
        document.body,
      )}
    </>
  )
}

function formatTimeAgo(timestamp) {
  const diff = Date.now() - new Date(timestamp).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return 'just now'
  if (mins < 60) return `${mins}m ago`
  const hrs = Math.floor(mins / 60)
  return `${hrs}h ${mins % 60}m ago`
}
