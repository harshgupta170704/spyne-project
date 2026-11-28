import { useEffect, useRef, useState } from "react";
import { Download, MoveHorizontal } from "lucide-react";

interface BeforeAfterSliderProps {
  beforeUrl: string;
  afterUrl: string;
  beforeLabel?: string;
  afterLabel?: string;
  downloadName?: string;
}

export function BeforeAfterSlider({
  beforeUrl,
  afterUrl,
  beforeLabel = "BEFORE · Dented",
  afterLabel = "AFTER · Repaired",
  downloadName = "spyne_repaired_car.jpg",
}: BeforeAfterSliderProps) {
  const [position, setPosition] = useState(50);
  const [dragging, setDragging] = useState(false);
  const [aspectRatio, setAspectRatio] = useState<number>(4 / 3);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    setAspectRatio(4 / 3);
  }, [beforeUrl, afterUrl]);

  const updateFromClientX = (clientX: number) => {
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const pct = ((clientX - rect.left) / rect.width) * 100;
    setPosition(Math.min(100, Math.max(0, Math.round(pct * 10) / 10)));
  };

  return (
    <div className="space-y-3">
      <div
        ref={containerRef}
        style={{ aspectRatio }}
        onPointerDown={(e) => {
          setDragging(true);
          e.currentTarget.setPointerCapture(e.pointerId);
          updateFromClientX(e.clientX);
        }}
        onPointerMove={(e) => {
          if (dragging) updateFromClientX(e.clientX);
        }}
        onPointerUp={() => setDragging(false)}
        onPointerCancel={() => setDragging(false)}
        className="relative w-full max-h-[520px] select-none overflow-hidden rounded-2xl border border-slate-200 bg-slate-900 shadow-md cursor-ew-resize touch-none"
      >
        {/* Base layer: Repaired After Image */}
        <img
          src={afterUrl}
          alt="After dent repair"
          onLoad={(e) => {
            const img = e.currentTarget;
            if (img.naturalWidth > 0 && img.naturalHeight > 0) {
              setAspectRatio(img.naturalWidth / img.naturalHeight);
            }
          }}
          className="h-full w-full object-contain pointer-events-none"
          draggable={false}
        />

        {/* Overlay layer: Original Before Image clipped to slider position */}
        <img
          src={beforeUrl}
          alt="Before dent repair"
          style={{ clipPath: `inset(0 ${100 - position}% 0 0)` }}
          className="absolute inset-0 h-full w-full object-contain pointer-events-none"
          draggable={false}
        />

        {/* Divider line + handle */}
        <div
          style={{ left: `${position}%` }}
          className="absolute inset-y-0 w-0.5 -translate-x-1/2 bg-white/95 shadow-[0_0_12px_rgba(0,0,0,0.45)] pointer-events-none"
        >
          <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 flex h-10 w-10 items-center justify-center rounded-full border-2 border-white bg-slate-900/90 text-white shadow-lg">
            <MoveHorizontal className="h-5 w-5" />
          </div>
        </div>

        {/* Corner labels */}
        <span className="absolute top-3 left-3 rounded-full bg-slate-950/75 px-3 py-1 text-xs font-semibold tracking-wide text-amber-300 backdrop-blur-sm pointer-events-none">
          {beforeLabel}
        </span>
        <span className="absolute top-3 right-3 rounded-full bg-emerald-600/90 px-3 py-1 text-xs font-semibold tracking-wide text-white backdrop-blur-sm pointer-events-none">
          {afterLabel}
        </span>
      </div>

      <div className="flex items-center justify-between gap-4">
        <input
          type="range"
          min={0}
          max={100}
          value={position}
          aria-label="Before and after comparison slider"
          onChange={(e) => setPosition(Number(e.target.value))}
          className="h-2 w-full cursor-pointer appearance-none rounded-lg bg-slate-200 accent-spyne-600"
        />
        <a
          href={afterUrl}
          download={downloadName}
          className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 shadow-sm transition hover:bg-slate-50"
        >
          <Download className="h-3.5 w-3.5" />
          Download After
        </a>
      </div>
    </div>
  );
}
