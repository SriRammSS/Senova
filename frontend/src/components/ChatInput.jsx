import { useEffect, useRef, useState } from 'react'
import { FiMic, FiMicOff, FiSend, FiVolume2, FiVolumeX } from 'react-icons/fi'

// ── Wake word: just "hey" at the start of an utterance ───────
// Captures everything after "hey" as the query.
// e.g. "hey where is my watch" → query = "where is my watch"
//      "hey" alone             → enter awake mode, listen for next sentence
const WAKE_RE = /^hey\s*(.*)/i

export default function ChatInput({
  onSend,
  disabled,
  onTranscriptChange,
  speechEnabled,
  onSpeechToggle,
  feedActive,
}) {
  const [text, setText]                     = useState('')
  const [voiceSupported, setVoiceSupported] = useState(false)
  // 'off' | 'starting' | 'wake' | 'awake' | 'manual'
  const [voiceState, setVoiceState]         = useState('off')
  const [micError, setMicError]             = useState('')

  // Stable refs — closures inside recognition handlers always see latest values
  const onSendRef   = useRef(onSend)
  const onTxRef     = useRef(onTranscriptChange)
  const disabledRef = useRef(disabled)
  useEffect(() => { onSendRef.current   = onSend },             [onSend])
  useEffect(() => { onTxRef.current     = onTranscriptChange }, [onTranscriptChange])
  useEffect(() => { disabledRef.current = disabled },           [disabled])

  const recRef      = useRef(null)   // active SpeechRecognition
  const vsRef       = useRef('off')  // mirrors voiceState for closures
  const stoppedRef  = useRef(false)
  const silenceRef  = useRef(null)
  const queryRef    = useRef('')

  function setVS(s) { vsRef.current = s; setVoiceState(s) }

  // ── Silence timer — sends query after 1.8 s of no new speech ──
  function clearSilence() {
    if (silenceRef.current) { clearTimeout(silenceRef.current); silenceRef.current = null }
  }
  function armSilence() {
    clearSilence()
    silenceRef.current = setTimeout(() => {
      if (recRef.current) try { recRef.current.stop() } catch {}
    }, 1800)
  }

  // ──────────────────────────────────────────────────────────────
  // Core wake listener — one continuous recognition session.
  // Non-continuous restarts (from onend) work without a user gesture
  // once the very first session was started inside a click handler.
  // ──────────────────────────────────────────────────────────────
  function launchWake() {
    if (stoppedRef.current || recRef.current) return
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SR) return

    const rec = new SR()
    rec.lang            = 'en-US'
    rec.continuous      = true
    rec.interimResults  = true
    rec.maxAlternatives = 1
    recRef.current = rec

    let awake = false
    setVS('wake')

    rec.onresult = (e) => {
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const chunk   = e.results[i][0].transcript.trim()
        const isFinal = e.results[i].isFinal

        if (!awake) {
          // ── Phase 1: listen for "hey" ───────────────────────
          const m = chunk.match(WAKE_RE)
          if (!m) continue

          awake = true
          const tail = m[1].trim()
          queryRef.current = tail
          setVS('awake')
          onTxRef.current(tail || '')
          setText(tail)
          armSilence()

        } else {
          // ── Phase 2: collect the full query ─────────────────
          // Strip wake word if it appears at start of this chunk
          const cleaned = chunk.replace(WAKE_RE, '$1').trim()
          // Always persist to ref (interim OR final) so the silence-triggered
          // onend always has the latest spoken text to send, even if the
          // browser hasn't fired a "final" result yet when rec.stop() is called.
          if (cleaned) queryRef.current = cleaned
          onTxRef.current(cleaned || '')
          setText(cleaned)
          armSilence()
        }
      }
    }

    rec.onerror = (err) => {
      if (err.error === 'not-allowed' || err.error === 'service-not-allowed') {
        recRef.current = null
        setVS('off')
        setMicError('Microphone access denied. Allow mic in browser settings.')
        return
      }
      // no-speech / aborted → let onend restart
    }

    rec.onend = () => {
      clearSilence()
      recRef.current = null

      if (awake) {
        const q = queryRef.current.trim()
        awake = false
        queryRef.current = ''
        onTxRef.current(null)
        setText('')
        setVS('wake')
        if (q && !disabledRef.current) onSendRef.current(q)
      } else {
        setVS('wake')
      }

      // Auto-restart — safe from onend without a new user gesture
      if (!stoppedRef.current && vsRef.current !== 'manual' && vsRef.current !== 'off') {
        setTimeout(launchWake, 300)
      }
    }

    try {
      rec.start()
    } catch (err) {
      console.warn('[Senova wake] start error:', err.message)
      recRef.current = null
      setVS('off')
    }
  }

  // ──────────────────────────────────────────────────────────────
  // Enable wake listener.
  // Must be triggered from a direct user click the FIRST time
  // so the browser grants microphone access synchronously.
  // After that, launchWake() restarts itself from onend.
  // ──────────────────────────────────────────────────────────────
  function enableVoice() {
    if (vsRef.current !== 'off') return
    stoppedRef.current = false
    setMicError('')
    setVS('starting')
    launchWake()
  }

  function disableVoice() {
    stoppedRef.current = true
    clearSilence()
    if (recRef.current) {
      recRef.current.onend   = null
      recRef.current.onerror = null
      try { recRef.current.abort() } catch {}
      recRef.current = null
    }
    onTxRef.current(null)
    setText('')
    queryRef.current = ''
    setVS('off')
  }

  // Cleanup on unmount
  useEffect(() => {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    setVoiceSupported(Boolean(SR))
    stoppedRef.current = false

    return () => {
      stoppedRef.current = true
      clearSilence()
      if (recRef.current) {
        recRef.current.onend   = null
        recRef.current.onerror = null
        try { recRef.current.abort() } catch {}
        recRef.current = null
      }
    }
  }, [])

  // ── Manual mic (non-continuous, auto-sends on silence) ───────
  function stopManual() {
    clearSilence()
    if (recRef.current) try { recRef.current.stop() } catch {}
  }

  function startManual() {
    if (disabled) return
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition
    if (!SR) return

    // Abort wake listener
    if (recRef.current) {
      recRef.current.onend   = null
      recRef.current.onerror = null
      try { recRef.current.abort() } catch {}
      recRef.current = null
    }
    clearSilence()

    const rec = new SR()
    rec.lang           = 'en-US'
    rec.continuous     = false
    rec.interimResults = true
    recRef.current     = rec
    setVS('manual')

    // Use a ref so onend always reads the latest transcript
    // (closure over `final` string variable loses updates after non-final events)
    const manualQueryRef = { current: '' }

    rec.onstart = () => onTxRef.current('')

    rec.onresult = (e) => {
      let finalText = ''
      let interim   = ''
      for (let i = 0; i < e.results.length; i++) {
        if (e.results[i].isFinal) finalText += e.results[i][0].transcript
        else interim += e.results[i][0].transcript
      }
      const combined = (finalText + interim).trim()
      // Always persist latest text — interim or final — so onend can send it
      if (combined) manualQueryRef.current = combined
      onTxRef.current(combined)
      setText(combined)
    }

    rec.onerror = () => {
      recRef.current = null
      setVS('off')
      onTxRef.current(null)
      if (!stoppedRef.current) setTimeout(launchWake, 400)
    }

    rec.onend = () => {
      const q = manualQueryRef.current.trim()
      manualQueryRef.current = ''
      recRef.current = null
      setVS('off')
      onTxRef.current(null)
      setText('')
      if (q && !disabledRef.current) onSendRef.current(q)
      if (!stoppedRef.current) setTimeout(launchWake, 400)
    }

    try { rec.start() } catch {
      recRef.current = null
      setVS('off')
    }
  }

  function toggleManual() {
    if (voiceState === 'manual') stopManual()
    else startManual()
  }

  // ── Typed submit ─────────────────────────────────────────────
  function handleSubmit(e) {
    e.preventDefault()
    const trimmed = text.trim()
    if (!trimmed || disabled) return
    onSendRef.current(trimmed)
    setText('')
    onTxRef.current(null)
    queryRef.current = ''
    clearSilence()
  }

  const isWake    = voiceState === 'wake' || voiceState === 'starting'
  const isAwake   = voiceState === 'awake'
  const isManual  = voiceState === 'manual'
  const isOff     = voiceState === 'off'
  const listening = isAwake || isManual

  return (
    <div className="chat-input-wrapper">

      {/* ── Wake status bar ───────────────────────────────── */}
      {voiceSupported && feedActive && (isWake || isAwake) && (
        <div className={`wake-status ${isAwake ? 'awake' : ''}`}>
          <span className="wake-dot" />
          <span className="wake-label">
            {isAwake
              ? 'Listening for your query…'
              : 'Say "Hey" to speak'}
          </span>
          <button type="button" className="wake-stop-btn" onClick={disableVoice} title="Disable voice">✕</button>
        </div>
      )}

      {/* ── Mic error ─────────────────────────────────────── */}
      {micError && (
        <div className="wake-status" style={{ color: '#f87171', borderTop: '1px solid rgba(248,113,113,0.2)' }}>
          <span className="wake-label">{micError}</span>
        </div>
      )}

      <form className="chat-input" onSubmit={handleSubmit}>

        {/* Speaker toggle */}
        <button
          type="button"
          className={`speech-toggle-button ${speechEnabled ? 'active' : ''}`}
          onClick={onSpeechToggle}
          title={speechEnabled ? 'Turn voice reading off' : 'Turn voice reading on'}
        >
          {speechEnabled ? <FiVolume2 /> : <FiVolumeX />}
        </button>

        {/* Mic button */}
        {voiceSupported && (
          isOff && feedActive
            ? (
              // First-time tap: starts the wake listener in a direct click context
              <button
                type="button"
                className="voice-button enable-wake"
                onClick={enableVoice}
                title='Tap once to enable voice — then say "Hey" to ask'
              >
                <FiMic />
              </button>
            ) : (
              <button
                type="button"
                className={`voice-button ${listening ? 'active' : isWake ? 'wake-active' : ''}`}
                onClick={isWake || isAwake ? disableVoice : toggleManual}
                disabled={disabled && !isManual}
                title={
                  isAwake  ? 'Listening… (click to cancel)' :
                  isWake   ? 'Voice on — say "Hey" (click to disable)' :
                  isManual ? 'Stop listening' :
                             'Click to speak'
                }
              >
                {isManual ? <FiMicOff /> : <FiMic />}
              </button>
            )
        )}

        <input
          type="text"
          value={text}
          onChange={e => setText(e.target.value)}
          placeholder={
            isAwake   ? 'Listening…' :
            isManual  ? 'Listening…' :
            isWake    ? 'Say "Hey" to speak, or type here…' :
                        'Ask Senova…'
          }
          disabled={disabled}
          autoFocus
        />

        <button type="submit" disabled={disabled || !text.trim()}>
          <FiSend />
        </button>
      </form>
    </div>
  )
}
