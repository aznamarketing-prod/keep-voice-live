// Keep Voice Live v1.2.0 — Hardware-Decoder-Safe HTML5 <video> Lip-Sync Overlay Bridge
// GPL-3.0-or-later · Injected On-Demand Only via Optional `scripting` + `activeTab`
//
// Engineering Guardrails:
// 1. ZERO retained `VideoFrame` instances: never calls `new VideoFrame(video)` across ticks, preventing
//    exhaustion of OS 16–32 surface hardware video decoder pools (D3D11 / VideoToolbox / VA-API).
// 2. GPU-resident WebGL2 `RGBA8` texture ring (`<= 36` slots, capped at `<= 1920x1080`, single WebGL2 context
//    with reusable 2D canvas pool fallback): blits `<video>` immediately inside `requestVideoFrameCallback`
//    so hardware decoder surfaces return to the browser instantaneously.
// 3. Monotonic wall-clock sync (`performance.now()`): stamps and dequeues frames by `performance.now() - delayMs`
//    rather than `video.currentTime`, maintaining accurate lip-sync across `0.5x–2.0x` `video.playbackRate`.
// 4. Mid-stream ABR resize, `object-fit` geometry matching beneath native player controls/captions,
//    instantaneous flush/hide on pause/seek/ratechange/tab-hide/context-loss, and automatic bypass on
//    DRM (`video.mediaKeys`), `MediaStream` (`srcObject`), PiP, or cross-origin tainted media.
"use strict";

(() => {
  const extApi = typeof browser !== "undefined" ? browser : chrome;

  if (window.__kvlVideoSyncBridge) {
    return window.__kvlVideoSyncBridge.getStatus();
  }

  const MAX_RING_SLOTS = 36;
  const MIN_RING_SLOTS = 12;
  const MAX_TEX_W = 1920;
  const MAX_TEX_H = 1080;

  const taintedVideos = new WeakSet();

  let syncEnabled = false;
  let targetDelayMs = 0;
  let currentState = "off"; // 'off' | 'syncing' | 'no-video' | 'bypassed-drm' | 'bypassed-live' | 'bypassed-cors' | 'bypassed-pip' | 'bypassed-context-lost'

  let targetVideo = null;
  let overlayCanvas = null;
  let gl = null;
  let glProgram = null;
  let glVao = null;
  let glUvBoundsLoc = null;
  let contextLost = false;

  // Fallback 2D canvas ring if WebGL2 is disabled in browser settings
  let ctx2d = null;
  let fallbackPool = [];

  let ringSlots = []; // { tex: WebGLTexture | null, canvas2d: HTMLCanvasElement | null, capturedAtMs: number }
  let ringCapacity = 24;
  let ringHead = 0; // Index of oldest valid frame
  let ringCount = 0; // Number of valid frames currently buffered

  let srcVideoW = 0;
  let srcVideoH = 0;
  let texW = 0;
  let texH = 0;

  let rvfcHandle = 0;
  let rafDrawHandle = 0;
  let videoScanTimer = 0;
  let resizeObs = null;
  let boundVideoListeners = [];

  const VERT_SRC = `#version 300 es
precision highp float;
uniform vec4 uUvBounds; // (u0, v0, u1, v1)
out vec2 vUv;
void main() {
  vec2 pos[4] = vec2[4](
    vec2(-1.0, -1.0),
    vec2( 1.0, -1.0),
    vec2(-1.0,  1.0),
    vec2( 1.0,  1.0)
  );
  vec2 rawUv[4] = vec2[4](
    vec2(0.0, 1.0),
    vec2(1.0, 1.0),
    vec2(0.0, 0.0),
    vec2(1.0, 0.0)
  );
  gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0);
  vUv = mix(uUvBounds.xy, uUvBounds.zw, rawUv[gl_VertexID]);
}
`;

  const FRAG_SRC = `#version 300 es
precision mediump float;
in vec2 vUv;
uniform sampler2D uTex;
out vec4 outColor;
void main() {
  outColor = texture(uTex, vUv);
}
`;

  function compileShader(glCtx, type, source) {
    const sh = glCtx.createShader(type);
    if (!sh) return null;
    glCtx.shaderSource(sh, source);
    glCtx.compileShader(sh);
    if (!glCtx.getShaderParameter(sh, glCtx.COMPILE_STATUS)) {
      glCtx.deleteShader(sh);
      return null;
    }
    return sh;
  }

  function initWebGl2(canvas) {
    const glCtx = canvas.getContext("webgl2", {
      alpha: false,
      antialias: false,
      depth: false,
      stencil: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: false,
      powerPreference: "low-power",
    });
    if (!glCtx) return false;

    const vs = compileShader(glCtx, glCtx.VERTEX_SHADER, VERT_SRC);
    const fs = compileShader(glCtx, glCtx.FRAGMENT_SHADER, FRAG_SRC);
    if (!vs || !fs) {
      if (vs) glCtx.deleteShader(vs);
      if (fs) glCtx.deleteShader(fs);
      return false;
    }

    const prog = glCtx.createProgram();
    if (!prog) return false;
    glCtx.attachShader(prog, vs);
    glCtx.attachShader(prog, fs);
    glCtx.linkProgram(prog);
    glCtx.deleteShader(vs);
    glCtx.deleteShader(fs);

    if (!glCtx.getProgramParameter(prog, glCtx.LINK_STATUS)) {
      glCtx.deleteProgram(prog);
      return false;
    }

    const vao = glCtx.createVertexArray();
    glCtx.useProgram(prog);
    glCtx.uniform1i(glCtx.getUniformLocation(prog, "uTex"), 0);
    glCtx.pixelStorei(glCtx.UNPACK_FLIP_Y_WEBGL, false);

    gl = glCtx;
    glProgram = prog;
    glVao = vao;
    glUvBoundsLoc = glCtx.getUniformLocation(prog, "uUvBounds");
    return true;
  }

  function computeTargetTexDimensions(vw, vh) {
    const scale = Math.min(1.0, MAX_TEX_W / Math.max(1, vw), MAX_TEX_H / Math.max(1, vh));
    return {
      w: Math.max(2, Math.round(vw * scale)),
      h: Math.max(2, Math.round(vh * scale)),
    };
  }

  function desiredRingCapacity() {
    const slots = Math.ceil((Math.max(80, targetDelayMs) / 1000) * 62) + 4;
    return Math.min(MAX_RING_SLOTS, Math.max(MIN_RING_SLOTS, slots));
  }

  function releaseRingResources() {
    if (gl && !contextLost) {
      for (const slot of ringSlots) {
        if (slot && slot.tex) {
          try {
            gl.deleteTexture(slot.tex);
          } catch {
            // ignore
          }
        }
      }
    }
    ringSlots = [];
    fallbackPool = [];
    ringHead = 0;
    ringCount = 0;
  }

  function flushRingAndHide() {
    ringHead = 0;
    ringCount = 0;
    if (overlayCanvas) {
      overlayCanvas.style.opacity = "0";
    }
  }

  function allocateRingForDimensions(vw, vh) {
    releaseRingResources();
    srcVideoW = vw;
    srcVideoH = vh;
    const dims = computeTargetTexDimensions(vw, vh);
    texW = dims.w;
    texH = dims.h;
    ringCapacity = desiredRingCapacity();

    if (overlayCanvas) {
      overlayCanvas.width = texW;
      overlayCanvas.height = texH;
    }

    for (let i = 0; i < ringCapacity; i++) {
      ringSlots.push({
        tex: null,
        canvas2d: null,
        capturedAtMs: 0,
      });
    }
  }

  function ensureSlotStorage(slot) {
    if (gl && !contextLost) {
      if (!slot.tex) {
        const tex = gl.createTexture();
        if (!tex) return false;
        gl.bindTexture(gl.TEXTURE_2D, tex);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(
          gl.TEXTURE_2D,
          0,
          gl.RGBA8,
          texW,
          texH,
          0,
          gl.RGBA,
          gl.UNSIGNED_BYTE,
          null
        );
        slot.tex = tex;
      }
      return true;
    }
    if (ctx2d) {
      if (!slot.canvas2d) {
        const c = document.createElement("canvas");
        c.width = texW;
        c.height = texH;
        slot.canvas2d = c;
        fallbackPool.push(c);
      }
      return true;
    }
    return false;
  }

  function pickBestVideoCandidate() {
    // Prefer explicit Firefox content-bridge hooked element if it is a <video>
    if (
      window.__kvlFirefoxBridge &&
      typeof window.__kvlFirefoxBridge.getActiveMediaElement === "function"
    ) {
      const hooked = window.__kvlFirefoxBridge.getActiveMediaElement();
      if (hooked && hooked.tagName === "VIDEO" && hooked.isConnected) {
        return hooked;
      }
    }

    const videos = Array.from(document.querySelectorAll("video"));
    let best = null;
    let bestScore = -1;

    for (const v of videos) {
      if (!v.isConnected) continue;
      const rect = v.getBoundingClientRect();
      if (rect.width < 48 || rect.height < 48) continue;
      const area = rect.width * rect.height;
      const isPlaying = !v.paused && !v.ended && v.readyState >= 2;
      const score = area * (isPlaying ? 10 : 1);
      if (score > bestScore) {
        bestScore = score;
        best = v;
      }
    }
    return best;
  }

  function evaluateVideoSafety(video) {
    if (!video || !video.isConnected) return "no-video";
    if (video.mediaKeys) return "bypassed-drm";
    if (video.srcObject) return "bypassed-live";
    if (
      document.pictureInPictureElement === video ||
      document.fullscreenElement === video
    ) {
      return "bypassed-pip";
    }
    if (taintedVideos.has(video)) return "bypassed-cors";
    return "ok";
  }

  // Computes exact rendered sub-rectangle & UV crop matching CSS object-fit
  let currentUvBounds = [0, 0, 1, 1];

  function syncOverlayGeometry() {
    if (!targetVideo || !overlayCanvas || !targetVideo.isConnected) return;
    const parent = targetVideo.parentElement;
    if (!parent) return;

    if (overlayCanvas.parentElement !== parent || overlayCanvas.previousElementSibling !== targetVideo) {
      try {
        targetVideo.insertAdjacentElement("afterend", overlayCanvas);
      } catch {
        return;
      }
    }

    const style = window.getComputedStyle(targetVideo);
    const boxW = targetVideo.offsetWidth;
    const boxH = targetVideo.offsetHeight;
    if (boxW < 16 || boxH < 16 || style.display === "none" || style.visibility === "hidden") {
      overlayCanvas.style.opacity = "0";
      return;
    }

    const vw = targetVideo.videoWidth || boxW;
    const vh = targetVideo.videoHeight || boxH;
    const fit = (style.objectFit || "contain").toLowerCase();

    let subX = 0;
    let subY = 0;
    let subW = boxW;
    let subH = boxH;
    let u0 = 0,
      v0 = 0,
      u1 = 1,
      v1 = 1;

    const videoAspect = vw / Math.max(1, vh);
    const boxAspect = boxW / Math.max(1, boxH);

    if (fit === "contain" || (fit === "scale-down" && (vw > boxW || vh > boxH))) {
      if (videoAspect > boxAspect) {
        subW = boxW;
        subH = boxW / videoAspect;
        subY = (boxH - subH) * 0.5;
      } else {
        subH = boxH;
        subW = boxH * videoAspect;
        subX = (boxW - subW) * 0.5;
      }
    } else if (fit === "cover") {
      if (videoAspect > boxAspect) {
        const visFrac = boxAspect / videoAspect;
        u0 = (1 - visFrac) * 0.5;
        u1 = 1 - u0;
      } else {
        const visFrac = videoAspect / boxAspect;
        v0 = (1 - visFrac) * 0.5;
        v1 = 1 - v0;
      }
    }

    currentUvBounds = [u0, v0, u1, v1];

    overlayCanvas.style.left = `${targetVideo.offsetLeft + subX}px`;
    overlayCanvas.style.top = `${targetVideo.offsetTop + subY}px`;
    overlayCanvas.style.width = `${subW}px`;
    overlayCanvas.style.height = `${subH}px`;
    overlayCanvas.style.zIndex = style.zIndex && style.zIndex !== "auto" ? style.zIndex : "";
    overlayCanvas.style.borderRadius = style.borderRadius || "0px";
    overlayCanvas.style.transform = style.transform !== "none" ? style.transform : "";
    overlayCanvas.style.transformOrigin = style.transformOrigin || "50% 50%";
  }

  function captureCurrentVideoFrame() {
    if (!syncEnabled || !targetVideo || !overlayCanvas || document.hidden) return;
    const safety = evaluateVideoSafety(targetVideo);
    if (safety !== "ok") {
      currentState = safety;
      flushRingAndHide();
      return;
    }

    if (targetVideo.paused || targetVideo.ended || targetVideo.seeking || targetVideo.readyState < 2) {
      flushRingAndHide();
      return;
    }

    const vw = targetVideo.videoWidth;
    const vh = targetVideo.videoHeight;
    if (vw < 16 || vh < 16) return;

    if (vw !== srcVideoW || vh !== srcVideoH || ringSlots.length === 0) {
      allocateRingForDimensions(vw, vh);
      syncOverlayGeometry();
    }

    let writeIdx;
    if (ringCount < ringCapacity) {
      writeIdx = (ringHead + ringCount) % ringCapacity;
    } else {
      // Ring full: overwrite oldest slot and advance ringHead
      writeIdx = ringHead;
      ringHead = (ringHead + 1) % ringCapacity;
      ringCount--;
    }

    const slot = ringSlots[writeIdx];
    if (!slot || !ensureSlotStorage(slot)) return;

    try {
      if (gl && !contextLost && slot.tex) {
        gl.bindTexture(gl.TEXTURE_2D, slot.tex);
        if (vw === texW && vh === texH) {
          gl.texSubImage2D(
            gl.TEXTURE_2D,
            0,
            0,
            0,
            gl.RGBA,
            gl.UNSIGNED_BYTE,
            targetVideo
          );
        } else {
          // Hardware downscale via texImage2D or intermediate draw when source exceeds 1080p
          if (!slot.canvas2d) {
            const scaleCanvas = document.createElement("canvas");
            scaleCanvas.width = texW;
            scaleCanvas.height = texH;
            slot.canvas2d = scaleCanvas;
          }
          const sCtx = slot.canvas2d.getContext("2d", { alpha: false });
          if (sCtx) {
            sCtx.drawImage(targetVideo, 0, 0, texW, texH);
            gl.texSubImage2D(
              gl.TEXTURE_2D,
              0,
              0,
              0,
              gl.RGBA,
              gl.UNSIGNED_BYTE,
              slot.canvas2d
            );
          }
        }
      } else if (ctx2d && slot.canvas2d) {
        const bCtx = slot.canvas2d.getContext("2d", { alpha: false });
        if (bCtx) {
          bCtx.drawImage(targetVideo, 0, 0, texW, texH);
        }
      } else {
        return;
      }
      slot.capturedAtMs = performance.now();
      ringCount++;
      currentState = "syncing";
    } catch (err) {
      if (err && (err.name === "SecurityError" || String(err.message || "").includes("cross-origin"))) {
        taintedVideos.add(targetVideo);
        currentState = "bypassed-cors";
        flushRingAndHide();
      }
    }
  }

  function scheduleNextVideoCapture() {
    if (!syncEnabled || !targetVideo) return;
    if (typeof targetVideo.requestVideoFrameCallback === "function") {
      rvfcHandle = targetVideo.requestVideoFrameCallback(() => {
        rvfcHandle = 0;
        captureCurrentVideoFrame();
        scheduleNextVideoCapture();
      });
    }
  }

  function renderLoop() {
    if (!syncEnabled) return;
    rafDrawHandle = window.requestAnimationFrame(renderLoop);

    if (!targetVideo || !overlayCanvas || document.hidden) {
      flushRingAndHide();
      return;
    }

    // Fallback frame capture when requestVideoFrameCallback is unavailable
    if (typeof targetVideo.requestVideoFrameCallback !== "function") {
      captureCurrentVideoFrame();
    }

    if (
      targetVideo.paused ||
      targetVideo.ended ||
      targetVideo.seeking ||
      ringCount === 0 ||
      targetDelayMs < 40
    ) {
      overlayCanvas.style.opacity = "0";
      return;
    }

    const desiredCaptureMs = performance.now() - targetDelayMs;
    const oldestSlot = ringSlots[ringHead];
    if (!oldestSlot || oldestSlot.capturedAtMs > desiredCaptureMs) {
      // Initial delay ring fill in progress; keep live underlying <video> visible until targetDelayMs reached
      overlayCanvas.style.opacity = "0";
      return;
    }

    // Advance ringHead to the newest slot whose capturedAtMs <= desiredCaptureMs
    let chosenIdx = ringHead;
    while (ringCount > 1) {
      const nextIdx = (ringHead + 1) % ringCapacity;
      const nextSlot = ringSlots[nextIdx];
      if (nextSlot && nextSlot.capturedAtMs <= desiredCaptureMs) {
        ringHead = nextIdx;
        ringCount--;
        chosenIdx = ringHead;
      } else {
        break;
      }
    }

    const chosen = ringSlots[chosenIdx];
    if (!chosen) return;

    if (gl && !contextLost && chosen.tex) {
      gl.viewport(0, 0, texW, texH);
      gl.useProgram(glProgram);
      gl.bindVertexArray(glVao);
      gl.uniform4f(
        glUvBoundsLoc,
        currentUvBounds[0],
        currentUvBounds[1],
        currentUvBounds[2],
        currentUvBounds[3]
      );
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, chosen.tex);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      overlayCanvas.style.opacity = "1";
    } else if (ctx2d && chosen.canvas2d) {
      const sx = currentUvBounds[0] * texW;
      const sy = currentUvBounds[1] * texH;
      const sw = (currentUvBounds[2] - currentUvBounds[0]) * texW;
      const sh = (currentUvBounds[3] - currentUvBounds[1]) * texH;
      ctx2d.drawImage(chosen.canvas2d, sx, sy, sw, sh, 0, 0, texW, texH);
      overlayCanvas.style.opacity = "1";
    }
  }

  function detachFromCurrentVideo() {
    if (targetVideo && rvfcHandle && typeof targetVideo.cancelVideoFrameCallback === "function") {
      try {
        targetVideo.cancelVideoFrameCallback(rvfcHandle);
      } catch {
        // ignore
      }
    }
    rvfcHandle = 0;

    for (const [el, evt, fn] of boundVideoListeners) {
      try {
        el.removeEventListener(evt, fn);
      } catch {
        // ignore
      }
    }
    boundVideoListeners = [];

    if (resizeObs) {
      try {
        resizeObs.disconnect();
      } catch {
        // ignore
      }
      resizeObs = null;
    }

    releaseRingResources();

    if (gl && !contextLost) {
      try {
        if (glVao) gl.deleteVertexArray(glVao);
        if (glProgram) gl.deleteProgram(glProgram);
      } catch {
        // ignore
      }
    }
    gl = null;
    glProgram = null;
    glVao = null;
    glUvBoundsLoc = null;
    ctx2d = null;
    contextLost = false;

    if (overlayCanvas && overlayCanvas.parentNode) {
      overlayCanvas.parentNode.removeChild(overlayCanvas);
    }
    overlayCanvas = null;
    targetVideo = null;
    srcVideoW = 0;
    srcVideoH = 0;
  }

  function addTrackedListener(el, evt, fn) {
    el.addEventListener(evt, fn, { passive: true });
    boundVideoListeners.push([el, evt, fn]);
  }

  function attachToVideo(video) {
    detachFromCurrentVideo();
    targetVideo = video;

    const safety = evaluateVideoSafety(video);
    if (safety !== "ok") {
      currentState = safety;
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.setAttribute("data-kvl-video-sync", "1");
    canvas.setAttribute("aria-hidden", "true");
    canvas.style.position = "absolute";
    canvas.style.pointerEvents = "none";
    canvas.style.margin = "0";
    canvas.style.padding = "0";
    canvas.style.border = "0";
    canvas.style.opacity = "0";
    canvas.style.transition = "opacity 90ms linear";

    canvas.addEventListener(
      "webglcontextlost",
      (e) => {
        e.preventDefault();
        contextLost = true;
        currentState = "bypassed-context-lost";
        flushRingAndHide();
      },
      false
    );

    if (!initWebGl2(canvas)) {
      ctx2d = canvas.getContext("2d", { alpha: false });
      if (!ctx2d) {
        currentState = "bypassed-context-lost";
        return;
      }
    }

    overlayCanvas = canvas;
    syncOverlayGeometry();

    if (typeof ResizeObserver === "function") {
      resizeObs = new ResizeObserver(() => {
        syncOverlayGeometry();
      });
      resizeObs.observe(video);
      if (video.parentElement) {
        resizeObs.observe(video.parentElement);
      }
    }

    const onFlushEvent = () => {
      flushRingAndHide();
    };
    const onPlayOrMeta = () => {
      syncOverlayGeometry();
      if (!rvfcHandle) {
        scheduleNextVideoCapture();
      }
    };
    const onPiPOrFullscreen = () => {
      const st = evaluateVideoSafety(video);
      if (st !== "ok") {
        currentState = st;
        flushRingAndHide();
      } else {
        syncOverlayGeometry();
      }
    };

    for (const evt of ["pause", "seeking", "seeked", "emptied", "ended", "ratechange"]) {
      addTrackedListener(video, evt, onFlushEvent);
    }
    for (const evt of ["play", "playing", "loadedmetadata", "resize"]) {
      addTrackedListener(video, evt, onPlayOrMeta);
    }
    addTrackedListener(video, "enterpictureinpicture", onPiPOrFullscreen);
    addTrackedListener(video, "leavepictureinpicture", onPiPOrFullscreen);
    addTrackedListener(document, "fullscreenchange", onPiPOrFullscreen);
    addTrackedListener(window, "resize", syncOverlayGeometry);
    addTrackedListener(document, "visibilitychange", () => {
      if (document.hidden) {
        flushRingAndHide();
      } else {
        syncOverlayGeometry();
      }
    });

    currentState = "syncing";
    scheduleNextVideoCapture();
  }

  function refreshVideoBinding() {
    if (!syncEnabled) return;
    const best = pickBestVideoCandidate();
    if (!best) {
      if (targetVideo) detachFromCurrentVideo();
      currentState = "no-video";
      return;
    }
    if (best !== targetVideo) {
      attachToVideo(best);
    } else {
      const safety = evaluateVideoSafety(best);
      if (safety !== "ok") {
        currentState = safety;
        flushRingAndHide();
      } else if (currentState !== "bypassed-context-lost") {
        currentState = "syncing";
        syncOverlayGeometry();
      }
    }
  }

  function stopSync() {
    syncEnabled = false;
    targetDelayMs = 0;
    currentState = "off";
    if (rafDrawHandle) {
      window.cancelAnimationFrame(rafDrawHandle);
      rafDrawHandle = 0;
    }
    if (videoScanTimer) {
      window.clearInterval(videoScanTimer);
      videoScanTimer = 0;
    }
    detachFromCurrentVideo();
  }

  function applySyncUpdate(enabled, delayMs) {
    if (!enabled || !(delayMs > 0)) {
      stopSync();
      return getStatus();
    }

    const prevCap = ringCapacity;
    targetDelayMs = Math.max(40, Math.min(600, Number(delayMs) || 280));
    const nextCap = desiredRingCapacity();

    if (!syncEnabled) {
      syncEnabled = true;
      refreshVideoBinding();
      if (!rafDrawHandle) {
        rafDrawHandle = window.requestAnimationFrame(renderLoop);
      }
      if (!videoScanTimer) {
        videoScanTimer = window.setInterval(refreshVideoBinding, 1500);
      }
    } else {
      if (nextCap > prevCap && srcVideoW > 0 && srcVideoH > 0) {
        allocateRingForDimensions(srcVideoW, srcVideoH);
      }
      refreshVideoBinding();
    }

    return getStatus();
  }

  function getStatus() {
    return {
      ok: true,
      enabled: syncEnabled,
      delayMs: targetDelayMs,
      videoSyncState: currentState,
    };
  }

  extApi.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || typeof msg.type !== "string") return false;
    if (msg.type === "KVL_VIDEO_SYNC_UPDATE") {
      sendResponse(applySyncUpdate(Boolean(msg.enabled), Number(msg.delayMs) || 0));
      return false;
    }
    if (msg.type === "KVL_VIDEO_SYNC_STATUS") {
      sendResponse(getStatus());
      return false;
    }
    return false;
  });

  window.addEventListener("pagehide", stopSync);

  window.__kvlVideoSyncBridge = {
    applySyncUpdate,
    stopSync,
    getStatus,
  };

  return getStatus();
})();
