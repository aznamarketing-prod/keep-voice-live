import React, { useEffect, useRef } from 'react';

interface WaveformStageProps {
  origLeft: Float32Array;
  procLeft: Float32Array;
  durationSec: number;
  currentTimeSec: number;
  activeChannel: 'original' | 'processed' | 'worklet';
  onSeek: (timeSec: number) => void;
}

export const WaveformStage: React.FC<WaveformStageProps> = ({
  origLeft,
  procLeft,
  durationSec,
  currentTimeSec,
  activeChannel,
  onSeek,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    const width = Math.max(320, Math.floor(rect.width));
    const height = Math.max(140, Math.floor(rect.height));

    canvas.width = width * dpr;
    canvas.height = height * dpr;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);

    // Clean clinical slate backdrop
    ctx.fillStyle = '#0F172A';
    ctx.fillRect(0, 0, width, height);

    // Subtle grid lines
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let g = 1; g < 4; g++) {
      const y = (height / 4) * g;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    for (let s = 1; s < Math.ceil(durationSec); s++) {
      const x = (s / durationSec) * width;
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }

    const midY = height / 2;
    const step = Math.max(1, Math.floor(origLeft.length / width));

    // Draw Original Mix envelope (muted slate)
    ctx.fillStyle =
      activeChannel === 'original'
        ? 'rgba(226, 232, 240, 0.55)'
        : 'rgba(148, 163, 184, 0.25)';
    for (let x = 0; x < width; x++) {
      const start = x * step;
      let min = 1;
      let max = -1;
      for (let i = 0; i < step && start + i < origLeft.length; i++) {
        const v = origLeft[start + i];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yTop = midY - max * (midY * 0.85);
      const yBot = midY - min * (midY * 0.85);
      ctx.fillRect(x, yTop, 1, Math.max(1, yBot - yTop));
    }

    // Draw Processed Candidate envelope (calibrated cyan/blue)
    ctx.fillStyle =
      activeChannel === 'original'
        ? 'rgba(56, 189, 248, 0.28)'
        : 'rgba(56, 189, 248, 0.85)';
    for (let x = 0; x < width; x++) {
      const start = x * step;
      let min = 1;
      let max = -1;
      for (let i = 0; i < step && start + i < procLeft.length; i++) {
        const v = procLeft[start + i];
        if (v < min) min = v;
        if (v > max) max = v;
      }
      const yTop = midY - max * (midY * 0.85);
      const yBot = midY - min * (midY * 0.85);
      ctx.fillRect(x, yTop, 1, Math.max(1, yBot - yTop));
    }

    // Playhead cursor
    const progress = durationSec > 0 ? Math.min(1, Math.max(0, currentTimeSec / durationSec)) : 0;
    const playX = progress * width;
    ctx.strokeStyle = '#F59E0B';
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(playX, 0);
    ctx.lineTo(playX, height);
    ctx.stroke();
  }, [origLeft, procLeft, durationSec, currentTimeSec, activeChannel]);

  const handleClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    onSeek(frac * durationSec);
  };

  return (
    <div className="relative rounded-lg border border-slate-200 overflow-hidden bg-slate-900">
      <div className="flex items-center justify-between px-3 py-1.5 border-b border-slate-800 text-[11px] font-mono text-slate-300">
        <div className="flex items-center gap-4">
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2.5 h-0.5 bg-slate-400" />
            Original Mix
          </span>
          <span className="flex items-center gap-1.5">
            <span className="inline-block w-2.5 h-0.5 bg-sky-400" />
            Processed Output
          </span>
        </div>
        <span className="tabular-nums text-slate-400">
          {currentTimeSec.toFixed(2)}s / {durationSec.toFixed(2)}s
        </span>
      </div>
      <canvas
        ref={canvasRef}
        onClick={handleClick}
        className="w-full h-40 block cursor-crosshair"
        aria-label="Synchronized Original vs Processed Audio Waveform"
      />
    </div>
  );
};
