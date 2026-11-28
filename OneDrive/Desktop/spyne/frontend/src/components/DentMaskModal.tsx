import { useEffect, useRef, useState } from "react";
import { Eraser, Paintbrush, Sparkles, X } from "lucide-react";

interface DentMaskModalProps {
  imageUrl: string;
  onCancel: () => void;
  onSubmit: (maskBlob: Blob | null) => void;
}

export function DentMaskModal({ imageUrl, onCancel, onSubmit }: DentMaskModalProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [drawing, setDrawing] = useState(false);
  const [brushSize, setBrushSize] = useState(28);
  const [hasStrokes, setHasStrokes] = useState(false);

  useEffect(() => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      const canvas = canvasRef.current;
      if (!canvas) return;
      canvas.width = img.naturalWidth;
      canvas.height = img.naturalHeight;
      const ctx = canvas.getContext("2d");
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    };
    img.src = imageUrl;
  }, [imageUrl]);

  const drawAtPointer = (clientX: number, clientY: number) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    const x = (clientX - rect.left) * scaleX;
    const y = (clientY - rect.top) * scaleY;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.fillStyle = "rgba(244, 63, 94, 0.72)";
    ctx.beginPath();
    ctx.arc(x, y, (brushSize * scaleX) / 2, 0, Math.PI * 2);
    ctx.fill();
    setHasStrokes(true);
  };

  const handleClear = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
    setHasStrokes(false);
  };

  const handleConfirm = () => {
    const canvas = canvasRef.current;
    if (!canvas || !hasStrokes) {
      onSubmit(null);
      return;
    }
    canvas.toBlob((blob) => {
      onSubmit(blob);
    }, "image/png");
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-3xl overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Mark Dents & Scratches to Fill</h3>
            <p className="text-xs text-slate-500">
              Brush directly over dents, creases, or paint scrapes so the repair engine fills those exact spots.
            </p>
          </div>
          <button
            type="button"
            onClick={onCancel}
            aria-label="Close brush modal"
            className="rounded-lg p-1.5 text-slate-500 hover:bg-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="bg-slate-900 p-4 flex justify-center">
          <div className="relative inline-block max-h-[60vh] overflow-hidden rounded-xl">
            <img
              src={imageUrl}
              alt="Car photo for dent marking"
              className="block max-h-[60vh] w-auto select-none pointer-events-none"
            />
            <canvas
              ref={canvasRef}
              onPointerDown={(e) => {
                setDrawing(true);
                e.currentTarget.setPointerCapture(e.pointerId);
                drawAtPointer(e.clientX, e.clientY);
              }}
              onPointerMove={(e) => {
                if (drawing) drawAtPointer(e.clientX, e.clientY);
              }}
              onPointerUp={() => setDrawing(false)}
              onPointerCancel={() => setDrawing(false)}
              className="absolute inset-0 h-full w-full cursor-crosshair touch-none"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 bg-slate-50 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <Paintbrush className="h-4 w-4 text-rose-500" />
            <label className="text-xs font-semibold text-slate-700">
              Brush Size
              <input
                type="range"
                min={10}
                max={64}
                value={brushSize}
                onChange={(e) => setBrushSize(Number(e.target.value))}
                className="ml-2 w-28 align-middle accent-spyne-600"
              />
            </label>
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-100"
            >
              <Eraser className="h-3.5 w-3.5" />
              Clear
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => onSubmit(null)}
              className="rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-100"
            >
              Skip Brush (Auto-Detect)
            </button>
            <button
              type="button"
              onClick={handleConfirm}
              className="inline-flex items-center gap-1.5 rounded-xl bg-spyne-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-spyne-700"
            >
              <Sparkles className="h-3.5 w-3.5" />
              {hasStrokes ? "Fill Marked Dents" : "Repair Full Car"}
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
