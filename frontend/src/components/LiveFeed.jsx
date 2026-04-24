import { useEffect, useRef, useState } from 'react'

// ── C1: Client-side motion detection ──────────────────────────────────────────
// Compare a tiny 32×32 greyscale thumbnail of the current frame against the
// previous upload. Skip the upload if the scene hasn't changed, and shorten
// the next interval if there's a lot of motion.
//
// Thresholds (normalised mean absolute difference over [0,1]):
//   < SKIP_BELOW  → scene is static; skip this upload entirely
//   > FAST_ABOVE  → fast motion; halve the interval for the next tick
//
// D1: Heartbeat override — regardless of motion score, force an upload every
// HEARTBEAT_MS milliseconds. This guarantees any scene change (new object,
// removed object, slow change, lighting shift) is captured within a bounded
// window even if the overall pixel diff stays below the motion threshold.
const MOTION_SKIP_BELOW  = 0.005
const MOTION_FAST_ABOVE  = 0.07
const MOTION_CANVAS_SIZE = 32
const HEARTBEAT_MS       = 20_000  // force upload at least every 20 s

function computeMotionScore(currentCanvas, prevPixels) {
  const mc = document.createElement('canvas')
  mc.width  = MOTION_CANVAS_SIZE
  mc.height = MOTION_CANVAS_SIZE
  const ctx = mc.getContext('2d')
  ctx.drawImage(currentCanvas, 0, 0, MOTION_CANVAS_SIZE, MOTION_CANVAS_SIZE)
  const cur = ctx.getImageData(0, 0, MOTION_CANVAS_SIZE, MOTION_CANVAS_SIZE).data

  if (!prevPixels || prevPixels.length !== cur.length) return 1.0  // first frame

  let diff = 0
  for (let i = 0; i < cur.length; i += 4) {
    // Luma approximation: 0.299R + 0.587G + 0.114B
    const c = cur[i]  * 0.299 + cur[i+1] * 0.587 + cur[i+2] * 0.114
    const p = prevPixels[i] * 0.299 + prevPixels[i+1] * 0.587 + prevPixels[i+2] * 0.114
    diff += Math.abs(c - p)
  }
  return diff / (MOTION_CANVAS_SIZE * MOTION_CANVAS_SIZE * 255)
}

export default function LiveFeed({ onFeedChange }) {
  const imgRef = useRef(null)
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const feedSocketRef = useRef(null)
  const uploadIntervalRef = useRef(null)
  const displayIntervalRef = useRef(null)
  const uploadBusyRef = useRef(false)
  const displayBusyRef = useRef(false)
  // C1: stores the RGBA pixels of the last uploaded frame for motion comparison
  const prevUploadPixelsRef = useRef(null)
  // D1: timestamp (ms) of the last frame that was actually sent to the server
  const lastUploadTimeRef = useRef(0)
  const [localCameraActive, setLocalCameraActive] = useState(false)
  const [cameraStarting, setCameraStarting] = useState(false)
  const [cameraError, setCameraError] = useState('')
  const [videoDevices, setVideoDevices] = useState([])
  const [selectedDeviceId, setSelectedDeviceId] = useState('')
  const [activeDeviceId, setActiveDeviceId] = useState('')
  const [activeCameraLabel, setActiveCameraLabel] = useState('')
  const [refreshingDevices, setRefreshingDevices] = useState(false)

  const capturePageUrl = `${window.location.protocol}//${window.location.hostname}:8010/capture`

  function stopLocalCapture() {
    if (uploadIntervalRef.current) {
      clearInterval(uploadIntervalRef.current)
      uploadIntervalRef.current = null
    }
    if (displayIntervalRef.current) {
      clearInterval(displayIntervalRef.current)
      displayIntervalRef.current = null
    }
    if (feedSocketRef.current) {
      feedSocketRef.current.close()
      feedSocketRef.current = null
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop()
      }
      streamRef.current = null
    }
    setLocalCameraActive(false)
    setActiveDeviceId('')
    setActiveCameraLabel('')
    prevUploadPixelsRef.current = null
    lastUploadTimeRef.current = 0
  }

  async function loadVideoDevices(preferredDeviceId = '') {
    try {
      // Browsers hide device labels and IDs until camera permission is granted.
      // Do a quick permission-trigger call first so enumerateDevices returns full info.
      let tempStream = null
      const existing = await navigator.mediaDevices.enumerateDevices()
      const hasPermission = existing.some(
        (d) => d.kind === 'videoinput' && d.label !== ''
      )
      if (!hasPermission) {
        try {
          tempStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false })
        } catch {
          // Permission denied — fall through and enumerate with whatever we have
        }
      }

      const devices = await navigator.mediaDevices.enumerateDevices()

      // Stop the permission-trigger stream now that enumeration is done
      if (tempStream) {
        for (const track of tempStream.getTracks()) track.stop()
      }

      const cameras = devices
        .filter((device) => device.kind === 'videoinput')
        .map((device, index) => ({
          deviceId: device.deviceId,
          label: device.label || `Camera ${index + 1}`,
        }))

      setVideoDevices(cameras)

      const nextDeviceId =
        preferredDeviceId ||
        selectedDeviceId ||
        (cameras.find((device) => /iphone|continuity/i.test(device.label))?.deviceId ?? '') ||
        cameras[0]?.deviceId ||
        ''

      if (nextDeviceId && nextDeviceId !== selectedDeviceId) {
        setSelectedDeviceId(nextDeviceId)
      }

      return cameras
    } catch {
      return []
    }
  }

  function drawVideoFrame() {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas || video.videoWidth === 0 || video.videoHeight === 0) {
      return false
    }
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height)
    return true
  }

  async function createBlob(quality, maxW = 0, maxH = 0) {
    if (!drawVideoFrame()) return null
    const canvas = canvasRef.current
    if (!maxW || (canvas.width <= maxW && canvas.height <= maxH)) {
      return new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', quality))
    }
    // Downscale into a temporary off-screen canvas
    const scale  = Math.min(maxW / canvas.width, maxH / canvas.height)
    const w      = Math.round(canvas.width  * scale)
    const h      = Math.round(canvas.height * scale)
    const small  = document.createElement('canvas')
    small.width  = w
    small.height = h
    small.getContext('2d').drawImage(canvas, 0, 0, w, h)
    return new Promise(resolve => small.toBlob(resolve, 'image/jpeg', quality))
  }

  async function uploadFrame() {
    if (uploadBusyRef.current) return
    uploadBusyRef.current = true
    try {
      const canvas = canvasRef.current
      if (!canvas || !drawVideoFrame()) return

      // ── D1: heartbeat override ───────────────────────────────────────────
      // Force an upload if HEARTBEAT_MS have elapsed since the last one,
      // bypassing the motion threshold entirely. This ensures any scene change
      // (new object, removed object, slow drift) is captured within a bounded
      // time window regardless of how little the overall frame hash changed.
      const now = Date.now()
      const heartbeat = now - lastUploadTimeRef.current >= HEARTBEAT_MS

      // ── C1: skip upload if scene is static (unless heartbeat overrides) ──
      const motionScore = computeMotionScore(canvas, prevUploadPixelsRef.current)
      if (motionScore < MOTION_SKIP_BELOW && !heartbeat) return

      lastUploadTimeRef.current = now

      // Update reference pixels for next comparison
      const mc  = document.createElement('canvas')
      mc.width  = MOTION_CANVAS_SIZE
      mc.height = MOTION_CANVAS_SIZE
      mc.getContext('2d').drawImage(canvas, 0, 0, MOTION_CANVAS_SIZE, MOTION_CANVAS_SIZE)
      const currentPixels = mc.getContext('2d').getImageData(0, 0, MOTION_CANVAS_SIZE, MOTION_CANVAS_SIZE).data.slice()
      prevUploadPixelsRef.current = currentPixels

      // ── Darkness gate: skip completely dark / camera-covered frames ──────
      // Mean luminance from the 32×32 motion canvas (free — already computed).
      // Threshold 15/255 ≈ 6% brightness — anything below is unreadable by
      // Florence-2 / YOLO / EasyOCR and wastes backend compute.
      let pixelSum = 0
      for (let i = 0; i < currentPixels.length; i += 4) {
        // Rec.709 luminance approximation
        pixelSum += currentPixels[i] * 0.2126 + currentPixels[i + 1] * 0.7152 + currentPixels[i + 2] * 0.0722
      }
      const meanLuminance = pixelSum / (MOTION_CANVAS_SIZE * MOTION_CANVAS_SIZE)
      if (meanLuminance < 15 && !heartbeat) return   // dark + not a forced heartbeat

      // Shorten next interval on fast motion (schedule extra upload in ~250ms)
      if (motionScore > MOTION_FAST_ABOVE && uploadIntervalRef.current) {
        clearInterval(uploadIntervalRef.current)
        uploadIntervalRef.current = null
        setTimeout(() => {
          uploadFrame()
          uploadIntervalRef.current = setInterval(uploadFrame, 500)
        }, 250)
      }

      const blob = await createBlob(0.82, 1280, 720)
      if (!blob) return
      const formData = new FormData()
      formData.append('file', blob, `frame_${Date.now()}.jpg`)
      await fetch('/api/frames', { method: 'POST', body: formData })
    } catch {
      setCameraError('Camera is on, but frame upload failed.')
    } finally {
      uploadBusyRef.current = false
    }
  }

  async function pushDisplayFrame() {
    const socket = feedSocketRef.current
    if (!socket || socket.readyState !== WebSocket.OPEN || displayBusyRef.current) {
      return
    }
    displayBusyRef.current = true
    try {
      const blob = await createBlob(0.35)
      if (!blob) {
        return
      }
      const buffer = await blob.arrayBuffer()
      socket.send(buffer)
    } catch {
      // Ignore transient display push errors; upload frames still drive the app.
    } finally {
      displayBusyRef.current = false
    }
  }

  async function startLocalCapture(deviceIdOverride = '') {
    if (cameraStarting) {
      return
    }
    setCameraStarting(true)
    setCameraError('')

    try {
      const requestedDeviceId = deviceIdOverride || selectedDeviceId
      const videoConstraints = requestedDeviceId
        ? {
            deviceId: { exact: requestedDeviceId },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }
        : {
            facingMode: 'environment',
            width: { ideal: 1280 },
            height: { ideal: 720 },
          }

      stopLocalCapture()

      const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      })

      streamRef.current = stream
      const video = videoRef.current
      video.srcObject = stream
      await video.play()

      const track = stream.getVideoTracks()[0]
      const settings = track?.getSettings?.() ?? {}
      const activeId = settings.deviceId || requestedDeviceId || ''

      const cameras = await loadVideoDevices(activeId)
      const matchedCamera = cameras.find((device) => device.deviceId === activeId)
      setActiveDeviceId(activeId)
      setSelectedDeviceId(activeId || requestedDeviceId || '')
      setActiveCameraLabel(matchedCamera?.label || track?.label || 'Current camera')

      const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
      const socket = new WebSocket(`${protocol}//${window.location.host}/ws/feed`)
      socket.binaryType = 'arraybuffer'
      socket.onopen = () => {
        displayIntervalRef.current = setInterval(pushDisplayFrame, 125)
      }
      socket.onclose = () => {
        if (displayIntervalRef.current) {
          clearInterval(displayIntervalRef.current)
          displayIntervalRef.current = null
        }
      }
      feedSocketRef.current = socket

      uploadIntervalRef.current = setInterval(uploadFrame, 500)
      await uploadFrame()

      setLocalCameraActive(true)
      onFeedChange?.(true)
    } catch {
      setCameraError('Camera access was denied, unavailable, or Safari could not switch to that camera.')
      stopLocalCapture()
      onFeedChange?.(false)
    } finally {
      setCameraStarting(false)
    }
  }

  async function handleSwitchCamera() {
    if (!selectedDeviceId || selectedDeviceId === activeDeviceId) {
      return
    }
    await startLocalCapture(selectedDeviceId)
  }

  async function handleRefreshDevices() {
    setRefreshingDevices(true)
    await loadVideoDevices()
    setRefreshingDevices(false)
  }

  useEffect(() => {
    let active = true
    let prevUrl = null

    async function poll() {
      while (active) {
        try {
          const res = await fetch('/api/frames/live', { cache: 'no-store' })
          if (res.ok) {
            const blob = await res.blob()
            const url = URL.createObjectURL(blob)
            if (imgRef.current) {
              imgRef.current.src = url
              onFeedChange?.(true)
            }
            if (prevUrl) URL.revokeObjectURL(prevUrl)
            prevUrl = url
          }
        } catch {}
        await new Promise(r => setTimeout(r, 100))
      }
    }

    loadVideoDevices()
    navigator.mediaDevices?.addEventListener?.('devicechange', loadVideoDevices)
    poll()
    return () => {
      active = false
      stopLocalCapture()
      navigator.mediaDevices?.removeEventListener?.('devicechange', loadVideoDevices)
      if (prevUrl) URL.revokeObjectURL(prevUrl)
    }
  }, [onFeedChange])

  return (
    <div className="live-feed">
      <img
        ref={imgRef}
        alt=""
        className={localCameraActive ? 'feed-hidden' : ''}
      />
      <video
        ref={videoRef}
        className={localCameraActive ? 'local-camera' : 'feed-hidden'}
        autoPlay
        muted
        playsInline
      />
      <canvas ref={canvasRef} className="feed-hidden" />

      {!localCameraActive && (
        <div className="setup-overlay">
          <div className="setup-card">

            {/* Logo */}
            <div className="setup-logo-mark">
              <div className="setup-logo-icon">
                <svg viewBox="0 0 24 24">
                  <path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z" />
                  <circle cx="12" cy="12" r="3" />
                </svg>
              </div>
              <div className="setup-logo-name">
                <span>S</span>enova
              </div>
            </div>

            {/* Quote */}
            <p className="setup-quote">
              "When you forget, I will remember for us both."
            </p>

            <div className="setup-divider" />

            {/* iPhone detected banner */}
            {videoDevices.some((d) => /desk view/i.test(d.label)) && (
              <div className="iphone-banner">
                <span className="iphone-banner-dot" />
                <span>
                  iPhone Continuity Camera connected.{' '}
                  <strong>MacBook Pro Camera</strong> is your iPhone&apos;s main lens.
                </span>
              </div>
            )}

            {/* Camera picker */}
            <div className="camera-picker">
              <p className="setup-field-label">Camera source</p>
              <div className="camera-picker-row">
                <select
                  id="camera-select"
                  value={selectedDeviceId}
                  onChange={(event) => setSelectedDeviceId(event.target.value)}
                >
                  {videoDevices.length === 0 && (
                    <option value="">Default camera</option>
                  )}
                  {videoDevices.map((device) => (
                    <option key={device.deviceId} value={device.deviceId}>
                      {device.label}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn-icon-sm"
                  onClick={handleRefreshDevices}
                  disabled={refreshingDevices}
                  title="Refresh camera list"
                >
                  {refreshingDevices ? '·' : '↺'}
                </button>
              </div>
            </div>

            {/* Actions */}
            <div className="setup-actions">
              <button
                type="button"
                className="btn btn-primary"
                onClick={() => startLocalCapture(selectedDeviceId)}
                disabled={cameraStarting}
              >
                {cameraStarting ? 'Starting...' : 'Start watching'}
              </button>
              <a
                className="btn btn-ghost"
                href={capturePageUrl}
                target="_blank"
                rel="noreferrer"
              >
                Open mobile capture
              </a>
            </div>

            {/* Hint */}
            {!videoDevices.some((d) => /desk view/i.test(d.label)) && (
              <p className="setup-hint">
                For iPhone Continuity Camera, open in <strong>Safari</strong> and tap{' '}
                <strong>↺</strong> after enabling it in{' '}
                <strong>Settings &rarr; AirPlay &amp; Handoff</strong>.
              </p>
            )}

            {cameraError && <p className="setup-error">{cameraError}</p>}
          </div>
        </div>
      )}

      {localCameraActive && (
        <div className="camera-toolbar">
          <div className="camera-toolbar-group">
            <span className="camera-toolbar-label">Camera</span>
            <select
              value={selectedDeviceId}
              onChange={(event) => setSelectedDeviceId(event.target.value)}
            >
              {videoDevices.map((device) => (
                <option key={device.deviceId} value={device.deviceId}>
                  {device.label}
                </option>
              ))}
            </select>
            <button
              type="button"
              className="btn-icon-sm"
              onClick={handleRefreshDevices}
              disabled={refreshingDevices}
              title="Refresh camera list"
            >
              {refreshingDevices ? '·' : '↺'}
            </button>
            <button
              type="button"
              className="btn btn-ghost"
              style={{ padding: '7px 12px', fontSize: '12px' }}
              onClick={handleSwitchCamera}
              disabled={cameraStarting || !selectedDeviceId || selectedDeviceId === activeDeviceId}
            >
              Switch
            </button>
          </div>
          {activeCameraLabel && (
            <span className="camera-toolbar-active">
              Using: {activeCameraLabel}
              {videoDevices.some((d) => /desk view/i.test(d.label)) && (
                <span className="camera-iphone-badge"> (iPhone CC active)</span>
              )}
            </span>
          )}
        </div>
      )}
    </div>
  )
}
