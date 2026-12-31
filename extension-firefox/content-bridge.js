// Keep Voice Live — Firefox Active-Tab Audio Bridge & Point-and-Pick Helper (GPL-3.0-or-later)
// Injected on demand ONLY via activeTab + scripting when the user clicks Turn ON or Alt+Shift+V.
// Architecture guardrails:
// 1. Pre-flight CORS check BEFORE calling createMediaElementSource() so un-CORS'd cross-origin media
//    is never permanently muted.
// 2. Parallel local dry-bypass GainNode (WeakMap graph): dryGain stays at 1.0 until background confirms
//    engine-ready, and immediately snaps back to 1.0 on port.onDisconnect (Firefox MV3 event-page sleep)
//    so resuming playback after a long pause never produces a silence gap.
// 3. Zero blob AudioWorklet or eval inside page CSP/Trusted Types; captures 512-sample stereo Int16 PCM
//    in the isolated content-script world and streams to moz-extension:// background.js.
"use strict";

(() => {
  const extApi = typeof browser !== "undefined" ? browser : chrome;

  if (!window.__kvlFirefoxBridge) {
    const CHUNK_SAMPLES = 512; // ~10.67 ms @ 48 kHz
    const elementGraphMap = new WeakMap();

    let activeElement = null;
    let activeGraph = null;
    let bridgePort = null;
    let userStopped = true;
    let engineReady = false;
    let reconnectTimer = null;
    let reconnectCount = 0;

    let pickerOverlayRoot = null;
    let pickerKeyHandler = null;
    let pickerCandidates = [];

    function getMediaElements() {
      return Array.from(document.querySelectorAll("video, audio"));
    }

    function isPlayableCandidate(el) {
      if (!el || !el.isConnected) return false;
      const hasSrc =
        Boolean(el.currentSrc) ||
        Boolean(el.src) ||
        Boolean(el.srcObject) ||
        Boolean(el.querySelector("source[src]"));
      if (!hasSrc && el.readyState === 0) return false;
      if (el.tagName === "VIDEO") {
        const rect = el.getBoundingClientRect();
        if (rect.width < 16 || rect.height < 16) {
          return !el.paused && !el.ended;
        }
      }
      return true;
    }

    function hasCrossOriginIframes() {
      const iframes = Array.from(document.querySelectorAll("iframe"));
      for (const frame of iframes) {
        const src = frame.getAttribute("src") || "";
        if (!src || src === "about:blank") continue;
        try {
          const url = new URL(src, window.location.href);
          if (url.protocol === "http:" || url.protocol === "https:") {
            if (url.origin !== window.location.origin) {
              const rect = frame.getBoundingClientRect();
              if (rect.width >= 40 && rect.height >= 40) {
                return true;
              }
            }
          }
        } catch {
          // Ignore malformed iframe src
        }
      }
      return false;
    }

    // Pre-flight CORS check MUST run BEFORE calling createMediaElementSource(el).
    function checkMediaCorsSafety(el) {
      if (el.srcObject) {
        return { safe: true, mode: "srcObject" };
      }

      const rawSrc =
        el.currentSrc ||
        el.src ||
        (el.querySelector("source[src]") ? el.querySelector("source[src]").src : "");

      if (!rawSrc) {
        // Element may attach a MediaSource dynamically via srcObject; safe if readyState > 0
        return { safe: true, mode: "empty-or-mse" };
      }

      if (
        rawSrc.startsWith("blob:") ||
        rawSrc.startsWith("data:") ||
        rawSrc.startsWith("mediastream:")
      ) {
        return { safe: true, mode: "blob-mse" };
      }

      try {
        const parsed = new URL(rawSrc, window.location.href);
        if (parsed.origin === window.location.origin) {
          return { safe: true, mode: "same-origin" };
        }
        const corsAttr = (el.crossOrigin || "").toLowerCase();
        if (corsAttr === "anonymous" || corsAttr === "use-credentials") {
          return { safe: true, mode: "explicit-cors" };
        }
        return {
          safe: false,
          reason: "cors-blocked",
          message:
            "This site's media server restricts local audio capture (cross-origin audio). Original audio was left untouched.",
        };
      } catch {
        return { safe: true, mode: "fallback" };
      }
    }

    function setDryGain(graph, targetValue, immediate) {
      if (!graph || !graph.dryGain || !graph.ctx) return;
      const now = graph.ctx.currentTime;
      const param = graph.dryGain.gain;
      try {
        param.cancelScheduledValues(now);
        if (immediate) {
          param.setValueAtTime(targetValue, now);
        } else {
          param.setTargetAtTime(targetValue, now, 0.008);
        }
      } catch {
        param.value = targetValue;
      }
    }

    function ensureElementGraph(el) {
      let graph = elementGraphMap.get(el);
      if (graph) return graph;

      const ctx = new AudioContext({ sampleRate: 48000, latencyHint: "interactive" });
      const source = ctx.createMediaElementSource(el);
      const dryGain = ctx.createGain();
      dryGain.gain.value = 1.0; // Always start with full original audio audible

      const silentSink = ctx.createGain();
      silentSink.gain.value = 0.0;

      // Parallel local dry bypass path: ALWAYS connected so port disconnect restores native audio instantly
      source.connect(dryGain);
      dryGain.connect(ctx.destination);

      // ScriptProcessorNode works inside content-script isolated world under strict YouTube CSP / Trusted Types
      const tapNode = ctx.createScriptProcessor(CHUNK_SAMPLES, 2, 2);
      const int16Scratch = new Int16Array(CHUNK_SAMPLES * 2);

      tapNode.onaudioprocess = (ev) => {
        if (!bridgePort || userStopped) return;
        const input = ev.inputBuffer;
        const inL = input.getChannelData(0);
        const inR = input.numberOfChannels > 1 ? input.getChannelData(1) : inL;

        for (let i = 0; i < CHUNK_SAMPLES; i++) {
          const l = inL[i] < -1 ? -1 : inL[i] > 1 ? 1 : inL[i];
          const r = inR[i] < -1 ? -1 : inR[i] > 1 ? 1 : inR[i];
          int16Scratch[i * 2] = l < 0 ? (l * 32768) | 0 : (l * 32767) | 0;
          int16Scratch[i * 2 + 1] = r < 0 ? (r * 32768) | 0 : (r * 32767) | 0;
        }

        try {
          bridgePort.postMessage({
            type: "pcm",
            sampleRate: ctx.sampleRate,
            pcm: int16Scratch,
          });
        } catch {
          // Port closed; onDisconnect handler restores dryGain immediately
        }
      };

      graph = {
        ctx,
        source,
        dryGain,
        silentSink,
        tapNode,
        tapConnected: false,
        playListener: null,
      };
      elementGraphMap.set(el, graph);
      return graph;
    }

    function connectTap(graph) {
      if (!graph || graph.tapConnected) return;
      graph.source.connect(graph.tapNode);
      graph.tapNode.connect(graph.silentSink);
      graph.silentSink.connect(graph.ctx.destination);
      graph.tapConnected = true;
    }

    function disconnectTap(graph) {
      if (!graph || !graph.tapConnected) return;
      try {
        graph.source.disconnect(graph.tapNode);
      } catch {
        // ignore
      }
      try {
        graph.tapNode.disconnect();
      } catch {
        // ignore
      }
      try {
        graph.silentSink.disconnect();
      } catch {
        // ignore
      }
      graph.tapConnected = false;
    }

    function detachPlayListener() {
      if (activeElement && activeGraph && activeGraph.playListener) {
        activeElement.removeEventListener("play", activeGraph.playListener);
        activeElement.removeEventListener("playing", activeGraph.playListener);
        activeGraph.playListener = null;
      }
    }

    function stopBridge(notifyBackground) {
      userStopped = true;
      engineReady = false;
      if (reconnectTimer) {
        clearTimeout(reconnectTimer);
        reconnectTimer = null;
      }
      detachPlayListener();

      if (activeGraph) {
        setDryGain(activeGraph, 1.0, false);
        disconnectTap(activeGraph);
      }

      const oldPort = bridgePort;
      bridgePort = null;
      if (oldPort) {
        try {
          if (notifyBackground) {
            oldPort.postMessage({ type: "bridge-stopping" });
          }
          oldPort.disconnect();
        } catch {
          // ignore
        }
      }
      if (window.__kvlVideoSyncBridge && typeof window.__kvlVideoSyncBridge.stopSync === "function") {
        window.__kvlVideoSyncBridge.stopSync();
      }
      activeElement = null;
      activeGraph = null;
    }

    function scheduleSleepRecoveryReconnect() {
      if (userStopped || !activeElement || !activeGraph) return;
      if (reconnectTimer) return;

      const attemptReconnect = () => {
        reconnectTimer = null;
        if (userStopped || !activeElement || !activeGraph) return;
        reconnectCount++;
        openBridgePort(activeElement, activeGraph, true);
      };

      // If the element is paused, wait until the user presses Play so we don't spin up the event page needlessly
      if (activeElement.paused || activeElement.ended) {
        if (!activeGraph.playListener) {
          activeGraph.playListener = () => {
            if (userStopped) return;
            detachPlayListener();
            attemptReconnect();
          };
          activeElement.addEventListener("play", activeGraph.playListener);
          activeElement.addEventListener("playing", activeGraph.playListener);
        }
      } else {
        reconnectTimer = setTimeout(attemptReconnect, 150);
      }
    }

    function openBridgePort(el, graph, isReconnect) {
      if (graph.ctx.state === "suspended") {
        void graph.ctx.resume();
      }
      connectTap(graph);
      engineReady = false;
      // Keep local original audio audible while background initializes or wakes from event-page sleep
      setDryGain(graph, 1.0, false);

      const port = extApi.runtime.connect({ name: "kvl-audio-bridge" });
      bridgePort = port;

      port.onMessage.addListener((msg) => {
        if (!msg || port !== bridgePort) return;
        if (msg.type === "engine-ready") {
          engineReady = true;
          // Smoothly mute local dry audio only once background DeepFilterNet3 output is live
          setDryGain(graph, 0.0, false);
        } else if (msg.type === "stop") {
          stopBridge(false);
        }
      });

      port.onDisconnect.addListener(() => {
        if (port !== bridgePort) return;
        bridgePort = null;
        engineReady = false;
        // CRITICAL: Immediately restore local dry audio (zero silence gap when MV3 event page suspends)
        setDryGain(graph, 1.0, true);
        if (!userStopped) {
          scheduleSleepRecoveryReconnect();
        }
      });

      port.postMessage({
        type: "hello",
        sampleRate: graph.ctx.sampleRate,
        isReconnect: Boolean(isReconnect),
        reconnectCount,
        pageTitle: document.title || window.location.hostname,
      });
    }

    function hookElement(el) {
      cleanupPicker();
      if (!el || !el.isConnected) {
        return { ok: false, message: "Selected media element is no longer on the page." };
      }

      const corsCheck = checkMediaCorsSafety(el);
      if (!corsCheck.safe) {
        void extApi.runtime.sendMessage({
          type: "KVL_BRIDGE_NOTICE",
          noticeText: corsCheck.message,
        });
        return { ok: false, reason: corsCheck.reason, message: corsCheck.message };
      }

      if (activeElement && activeElement !== el) {
        stopBridge(false);
      }

      let graph;
      try {
        graph = ensureElementGraph(el);
      } catch (err) {
        const message =
          err instanceof Error ? err.message : "Could not attach to this media player.";
        void extApi.runtime.sendMessage({
          type: "KVL_BRIDGE_NOTICE",
          noticeText: message,
        });
        return { ok: false, message };
      }

      activeElement = el;
      activeGraph = graph;
      userStopped = false;
      reconnectCount = 0;
      openBridgePort(el, graph, false);

      return { ok: true, corsMode: corsCheck.mode };
    }

    function cleanupPicker() {
      if (pickerKeyHandler) {
        window.removeEventListener("keydown", pickerKeyHandler, true);
        pickerKeyHandler = null;
      }
      if (pickerOverlayRoot && pickerOverlayRoot.parentNode) {
        pickerOverlayRoot.parentNode.removeChild(pickerOverlayRoot);
      }
      pickerOverlayRoot = null;
      pickerCandidates = [];
    }

    function startPicker(showBanner) {
      cleanupPicker();
      const candidates = getMediaElements().filter(isPlayableCandidate);
      if (candidates.length === 0) return { count: 0 };

      pickerCandidates = candidates;
      const root = document.createElement("div");
      root.id = "kvl-firefox-picker-root";
      root.style.position = "fixed";
      root.style.inset = "0";
      root.style.zIndex = "2147483646";
      root.style.pointerEvents = "none";
      root.style.fontFamily = '-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';

      if (showBanner && window === window.top) {
        const banner = document.createElement("div");
        banner.style.position = "fixed";
        banner.style.top = "14px";
        banner.style.left = "50%";
        banner.style.transform = "translateX(-50%)";
        banner.style.pointerEvents = "auto";
        banner.style.background = "#0f172a";
        banner.style.color = "#f8fafc";
        banner.style.border = "1px solid #14b8a6";
        banner.style.borderRadius = "8px";
        banner.style.padding = "8px 14px";
        banner.style.fontSize = "13px";
        banner.style.fontWeight = "600";
        banner.style.boxShadow = "0 10px 25px rgba(15, 23, 42, 0.35)";
        banner.style.display = "flex";
        banner.style.alignItems = "center";
        banner.style.gap = "10px";

        const label = document.createElement("span");
        label.textContent = "Keep Voice Live: Click a highlighted player to filter voice";

        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.textContent = "Cancel (Esc)";
        cancelBtn.style.background = "#1e293b";
        cancelBtn.style.color = "#e2e8f0";
        cancelBtn.style.border = "1px solid #475569";
        cancelBtn.style.borderRadius = "5px";
        cancelBtn.style.padding = "3px 8px";
        cancelBtn.style.fontSize = "11px";
        cancelBtn.style.cursor = "pointer";
        cancelBtn.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          cleanupPicker();
          void extApi.runtime.sendMessage({ type: "KVL_PICKER_CANCELLED" });
        });

        banner.appendChild(label);
        banner.appendChild(cancelBtn);
        root.appendChild(banner);
      }

      candidates.forEach((el, idx) => {
        const rect = el.getBoundingClientRect();
        const box = document.createElement("button");
        box.type = "button";
        box.setAttribute("aria-label", `Filter audio on player ${idx + 1}`);
        box.style.position = "fixed";
        box.style.left = `${Math.max(4, rect.left)}px`;
        box.style.top = `${Math.max(4, rect.top)}px`;
        box.style.width = `${Math.max(64, rect.width)}px`;
        box.style.height = `${Math.max(36, rect.height)}px`;
        box.style.pointerEvents = "auto";
        box.style.cursor = "pointer";
        box.style.background = "rgba(20, 184, 166, 0.14)";
        box.style.border = "3px solid #14b8a6";
        box.style.borderRadius = "8px";
        box.style.padding = "0";
        box.style.margin = "0";
        box.style.display = "flex";
        box.style.alignItems = "flex-start";
        box.style.justifyContent = "flex-start";

        const tag = document.createElement("span");
        tag.textContent = el.paused ? `Player ${idx + 1} (Paused)` : `Player ${idx + 1} · Click to Filter`;
        tag.style.background = "#0f766e";
        tag.style.color = "#ffffff";
        tag.style.fontSize = "11px";
        tag.style.fontWeight = "700";
        tag.style.padding = "4px 8px";
        tag.style.borderBottomRightRadius = "6px";
        box.appendChild(tag);

        box.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          void extApi.runtime.sendMessage({ type: "KVL_PICKER_SELECTED" });
          hookElement(el);
        });

        root.appendChild(box);
      });

      document.documentElement.appendChild(root);
      pickerOverlayRoot = root;

      pickerKeyHandler = (e) => {
        if (e.key === "Escape") {
          e.preventDefault();
          cleanupPicker();
          void extApi.runtime.sendMessage({ type: "KVL_PICKER_CANCELLED" });
        }
      };
      window.addEventListener("keydown", pickerKeyHandler, true);

      return { count: candidates.length };
    }

    function inspect() {
      const all = getMediaElements();
      const playable = all.filter(isPlayableCandidate);
      const playingCount = playable.filter((el) => !el.paused && !el.ended).length;
      return {
        isTop: window === window.top,
        totalCount: all.length,
        playableCount: playable.length,
        playingCount,
        hasCrossOriginIframes: hasCrossOriginIframes(),
      };
    }

    function autoHookSingle() {
      const candidates = getMediaElements().filter(isPlayableCandidate);
      if (candidates.length === 0) {
        return { ok: false, message: "No playable media element found in this frame." };
      }
      // Prefer an actively playing element if one exists
      const chosen = candidates.find((el) => !el.paused && !el.ended) || candidates[0];
      return hookElement(chosen);
    }

    extApi.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
      if (!msg || typeof msg.type !== "string") return false;
      if (msg.type === "KVL_AUTO_HOOK") {
        sendResponse(autoHookSingle());
        return false;
      }
      if (msg.type === "KVL_START_PICKER") {
        sendResponse(startPicker(Boolean(msg.showBanner)));
        return false;
      }
      if (msg.type === "KVL_CANCEL_PICKER") {
        cleanupPicker();
        sendResponse({ ok: true });
        return false;
      }
      if (msg.type === "KVL_STOP_BRIDGE") {
        cleanupPicker();
        stopBridge(false);
        sendResponse({ ok: true });
        return false;
      }
      return false;
    });

    window.addEventListener("pagehide", () => {
      cleanupPicker();
      stopBridge(true);
    });

    window.__kvlFirefoxBridge = {
      inspect,
      stopBridge,
      cleanupPicker,
      getActiveMediaElement: () => activeElement,
    };
  }

  // Return inspection snapshot as completion value of scripting.executeScript
  return window.__kvlFirefoxBridge.inspect();
})();
