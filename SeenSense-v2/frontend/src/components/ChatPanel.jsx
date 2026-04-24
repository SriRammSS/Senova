import { useState, useRef, useEffect } from 'react'
import MessageBubble from './MessageBubble'
import ChatInput from './ChatInput'

// ─── Audio unlock (Chrome autoplay policy) ───────────────────────────────────
const _audioEl = new Audio()
let _audioUnlocked = false

function _unlockAudio() {
  if (_audioUnlocked) return
  _audioUnlocked = true
  _audioEl.src = 'data:audio/wav;base64,UklGRiQAAABXQVZFZm10IBAAAAABAAEARKwAAIhYAQACABAAZGF0YQAAAAA='
  _audioEl.play().catch(() => {})
}

document.addEventListener('pointerdown', _unlockAudio, { once: true })
document.addEventListener('keydown',     _unlockAudio, { once: true })

// ─── TTS — sentence-pipelined, cancellable ────────────────────────────────────
// B2: Fire TTS per sentence boundary so voice starts ~2-4s before the full
//     Claude answer has finished generating.

let _ttsGeneration = 0
const _ttsQueue = []
let   _ttsQueuePlaying = false

function stopTTSPlayback() {
  _ttsGeneration++
  _ttsQueue.length = 0
  _ttsQueuePlaying = false
  try { _audioEl.pause(); _audioEl.currentTime = 0; _audioEl.src = '' } catch {}
}

async function _playNextQueued() {
  if (_ttsQueue.length === 0) { _ttsQueuePlaying = false; return }
  _ttsQueuePlaying = true
  const { text, gen } = _ttsQueue.shift()
  if (gen !== _ttsGeneration) { _ttsQueuePlaying = false; return }

  try {
    const res = await fetch('/api/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    })
    if (!res.ok || gen !== _ttsGeneration) { _ttsQueuePlaying = false; return }
    const blob = await res.blob()
    if (gen !== _ttsGeneration) { _ttsQueuePlaying = false; return }

    const url = URL.createObjectURL(blob)
    _audioEl.onended = () => { URL.revokeObjectURL(url); _playNextQueued() }
    _audioEl.onerror = () => { URL.revokeObjectURL(url); _playNextQueued() }
    _audioEl.src = url
    _audioEl.load()
    await _audioEl.play().catch(() => {})
  } catch {
    _ttsQueuePlaying = false
    _playNextQueued()
  }
}

function _enqueueTTS(text, gen) {
  if (!text || !text.trim()) return
  _ttsQueue.push({ text: text.trim(), gen })
  if (!_ttsQueuePlaying) _playNextQueued()
}

// Sentence splitter: fire TTS as soon as a sentence ends mid-stream.
// Keeps a rolling accumulator; when a sentence boundary is detected and
// the sentence is long enough (>15 chars) it fires immediately.
const _SENTENCE_END = /([.!?])\s+|([.!?])$/

function createTTSAccumulator(speechEnabled) {
  let buf = ''
  return {
    feed(token) {
      if (!speechEnabled) return
      buf += token
      while (true) {
        const m = _SENTENCE_END.exec(buf)
        if (!m) break
        const end = m.index + m[0].length
        const sentence = buf.slice(0, end).trim()
        buf = buf.slice(end)
        if (sentence.length >= 15) _enqueueTTS(sentence, _ttsGeneration)
      }
    },
    flush() {
      if (!speechEnabled) return
      const sentence = buf.trim()
      buf = ''
      if (sentence.length >= 5) _enqueueTTS(sentence, _ttsGeneration)
    },
  }
}

// ─── SSE helpers ──────────────────────────────────────────────────────────────

function parseSSE(raw) {
  const events = []
  const lines  = raw.split('\n')
  let eventType = 'message'
  let dataLines = []

  for (const line of lines) {
    if (line.startsWith('event:')) {
      eventType = line.slice(6).trim()
    } else if (line.startsWith('data:')) {
      dataLines.push(line.slice(5).trim())
    } else if (line === '') {
      if (dataLines.length > 0) {
        events.push({ type: eventType, data: dataLines.join('\n') })
        eventType = 'message'
        dataLines = []
      }
    }
  }
  return events
}

// ─── Session / message factories ──────────────────────────────────────────────

function createSessionId() {
  return window.crypto?.randomUUID?.() ?? `s-${Date.now()}-${Math.random().toString(36).slice(2)}`
}

function uid() {
  return window.crypto?.randomUUID?.() ?? `m-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
}

function createUserMessage(text) {
  return { id: uid(), role: 'user', text, createdAt: new Date().toISOString() }
}

function inferLabels(data) {
  const labels = new Set()
  for (const hit of data.object_hits || []) if (hit?.label) labels.add(String(hit.label).toLowerCase())
  for (const hit of data.semantic_hits || []) for (const l of hit?.object_labels || []) if (l) labels.add(String(l).toLowerCase())
  return Array.from(labels)
}

function buildAnchor(data) {
  if (data.best_frame) return { type: 'frame',  label: data.object_hits?.[0]?.label || null, bestFrame: data.best_frame }
  if (data.best_memory) return { type: 'memory', label: data.best_memory?.object_labels?.[0] || null, bestMemory: data.best_memory }
  return null
}

function createAssistantMessage(data) {
  return {
    id: uid(),
    role: 'assistant',
    text: data.answer || '',
    createdAt: new Date().toISOString(),
    bestFrame: data.best_frame || null,
    allFrames: data.all_frames || [],
    bestMemory: data.best_memory || null,
    allMemories: data.all_memories || [],
    objectHits: data.object_hits || [],
    semanticHits: data.semantic_hits || [],
    mode: data.mode || null,
    inferredLabels: inferLabels(data),
    anchor: buildAnchor(data),
  }
}

function toConversationItem(message) {
  return {
    id: message.id,
    role: message.role,
    text: message.text,
    created_at: message.createdAt,
    labels: message.inferredLabels || [],
    mode: message.mode || null,
    best_frame: message.bestFrame || null,
    all_frames: message.allFrames || [],
    best_memory: message.bestMemory || null,
    all_memories: message.allMemories || [],
    object_hits: message.objectHits || [],
    semantic_hits: message.semanticHits || [],
    anchor: message.anchor
      ? { type: message.anchor.type, label: message.anchor.label || null,
          best_frame: message.anchor.bestFrame || null, best_memory: message.anchor.bestMemory || null }
      : null,
  }
}

// ─── ChatPanel ────────────────────────────────────────────────────────────────

export default function ChatPanel({ onStatusChange, feedActive }) {
  const [messages,       setMessages]       = useState([])
  const [loading,        setLoading]        = useState(false)
  const [liveTranscript, setLiveTranscript] = useState(null)
  const [speechEnabled,  setSpeechEnabled]  = useState(() => {
    const stored = window.localStorage.getItem('senova_speech_enabled')
    return stored === null ? false : stored === 'true'
  })

  const scrollRef    = useRef(null)
  const wsRef        = useRef(null)
  const sessionIdRef = useRef(createSessionId())

  // Auto-scroll
  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [messages, loading, liveTranscript])

  useEffect(() => {
    window.localStorage.setItem('senova_speech_enabled', String(speechEnabled))
    if (!speechEnabled) stopTTSPlayback()
  }, [speechEnabled])

  // Voice WebSocket (phone → laptop relay)
  useEffect(() => {
    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    const wsUrl = `${proto}//${window.location.host}/ws/voice`

    function connect() {
      const ws = new WebSocket(wsUrl)
      wsRef.current = ws

      ws.onmessage = (event) => {
        let msg
        try { msg = JSON.parse(event.data) } catch { return }
        if (msg.type === 'interim') {
          setLiveTranscript(msg.text || '')
        } else if (msg.type === 'question') {
          setLiveTranscript(null)
          setMessages(prev => [...prev, createUserMessage(msg.text)])
          setLoading(true)
          onStatusChange?.('thinking')
        } else if (msg.type === 'thinking') {
          setLoading(true)
          onStatusChange?.('thinking')
        } else if (msg.type === 'answer') {
          setLoading(false)
          onStatusChange?.('idle')
          setMessages(prev => [...prev, createAssistantMessage(msg)])
          if (msg.answer && speechEnabled) {
            stopTTSPlayback()
            _ttsGeneration++
            _enqueueTTS(msg.answer, _ttsGeneration)
          }
        }
      }

      ws.onclose = () => setTimeout(connect, 1500)
      ws.onerror = () => ws.close()
    }

    connect()
    return () => {
      if (wsRef.current) { wsRef.current.onclose = null; wsRef.current.close() }
    }
  }, [onStatusChange])

  // ── B1 + B2: SSE streaming ask ─────────────────────────────────────────────
  async function handleSend(text) {
    const userMessage = createUserMessage(text)
    const nextMessages = [...messages, userMessage]
    const recentTurns  = nextMessages.slice(-6).map(toConversationItem)
    const convItems    = nextMessages.filter(m => m.role === 'assistant').map(toConversationItem)
    const lastAI = nextMessages.filter(m => m.role === 'assistant')
    const activeAnchor = lastAI.length > 0 ? toConversationItem(lastAI[lastAI.length - 1]).anchor : null

    setMessages(nextMessages)
    setLoading(true)
    onStatusChange?.('thinking')
    setLiveTranscript(null)

    // Cancel any in-flight TTS
    if (speechEnabled) stopTTSPlayback()

    // Streaming message placeholder (updated token-by-token)
    const streamingId = uid()
    let accumulated = ''
    let metaData = null
    const ttsAccum = createTTSAccumulator(speechEnabled)

    // Insert blank streaming bubble immediately
    setMessages(prev => [...prev, {
      id: streamingId,
      role: 'assistant',
      text: '',
      createdAt: new Date().toISOString(),
      streaming: true,
      bestFrame: null,
      allFrames: [],
    }])

    try {
      const res = await fetch('/api/ask', {
        method:  'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          question: text,
          session_id: sessionIdRef.current,
          recent_turns: recentTurns,
          conversation_items: convItems,
          active_anchor: activeAnchor,
        }),
      })

      if (!res.ok) throw new Error(`HTTP ${res.status}`)

      const reader  = res.body.getReader()
      const decoder = new TextDecoder()
      let sseBuffer = ''

      while (true) {
        const { done, value } = await reader.read()
        if (done) break

        sseBuffer += decoder.decode(value, { stream: true })

        // Process all complete SSE frames in the buffer
        const lastDouble = sseBuffer.lastIndexOf('\n\n')
        if (lastDouble === -1) continue

        const toProcess = sseBuffer.slice(0, lastDouble + 2)
        sseBuffer = sseBuffer.slice(lastDouble + 2)

        for (const ev of parseSSE(toProcess)) {
          try {
            const payload = JSON.parse(ev.data)

            if (ev.type === 'metadata') {
              metaData = payload
              // Show frames in bubble as soon as metadata arrives
              setMessages(prev => prev.map(m =>
                m.id === streamingId
                  ? { ...m, allFrames: payload.frames || [] }
                  : m
              ))
              onStatusChange?.('answering')
              setLoading(false)

            } else if (ev.type === 'token') {
              accumulated += payload.text
              ttsAccum.feed(payload.text)
              setMessages(prev => prev.map(m =>
                m.id === streamingId ? { ...m, text: accumulated } : m
              ))

            } else if (ev.type === 'done') {
              ttsAccum.flush()
              const finalMsg = createAssistantMessage({
                ...payload,
                answer: payload.answer || accumulated,
                object_hits:   metaData?.object_hits   || [],
                semantic_hits: metaData?.semantic_hits || [],
              })
              finalMsg.id = streamingId
              setMessages(prev => prev.map(m => m.id === streamingId ? finalMsg : m))
              onStatusChange?.('idle')

            } else if (ev.type === 'error') {
              setMessages(prev => prev.map(m =>
                m.id === streamingId
                  ? { ...m, text: payload.message || "Something went wrong.", streaming: false }
                  : m
              ))
              onStatusChange?.('idle')
            }
          } catch { /* ignore malformed SSE frame */ }
        }
      }
    } catch (err) {
      ttsAccum.flush()
      setMessages(prev => prev.map(m =>
        m.id === streamingId
          ? { ...m, text: "I'm having trouble right now. Is the camera connected?", streaming: false }
          : m
      ))
      onStatusChange?.('idle')
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="chat-panel">
      <div className="chat-messages" ref={scrollRef}>
        {messages.length === 0 && liveTranscript === null && (
          <div className="chat-empty">
            <p className="chat-empty-quote">
              "When you forget,<br />
              <em>I will remember</em><br />
              for us both."
            </p>
            <div className="chat-empty-line" />
            <p className="chat-empty-hint">
              "Where are my keys?"<br />
              "What's on the table?"
            </p>
          </div>
        )}

        {messages.map(msg => (
          <MessageBubble key={msg.id} message={msg} />
        ))}

        {liveTranscript !== null && (
          <div className="message user">
            <div className="bubble live-bubble">
              {liveTranscript
                ? liveTranscript
                : <span className="live-placeholder">Listening...</span>}
              <span className="live-cursor" />
            </div>
          </div>
        )}

        {loading && (
          <div className="message assistant">
            <div className="bubble thinking">
              <span className="dot-pulse" />
              <span className="dot-pulse d2" />
              <span className="dot-pulse d3" />
            </div>
          </div>
        )}
      </div>

      <ChatInput
        onSend={handleSend}
        disabled={loading}
        onTranscriptChange={setLiveTranscript}
        speechEnabled={speechEnabled}
        onSpeechToggle={() => setSpeechEnabled(prev => !prev)}
        feedActive={feedActive}
      />
    </div>
  )
}
