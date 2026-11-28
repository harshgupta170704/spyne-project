import { useEffect, useRef, useState } from "react";
import { motion } from "framer-motion";
import {
  Camera,
  CheckCheck,
  Clock,
  ImagePlus,
  Loader2,
  Paintbrush,
  RotateCcw,
  Send,
  ShieldCheck,
  Sparkles,
  Wrench,
} from "lucide-react";

import { resetMessages, sendTextOrButton, uploadCarPhoto } from "../api/client";
import type {
  ChatMessage,
  ProviderPreference,
  RepairJob,
  RepairMode,
  SampleCar,
} from "../types";
import { BeforeAfterSlider } from "./BeforeAfterSlider";
import { DentMaskModal } from "./DentMaskModal";

interface WhatsAppSimulatorProps {
  samples: SampleCar[];
  messages: ChatMessage[];
  activeProvider: ProviderPreference;
  activeJob: RepairJob | null;
  onMessagesChange: (msgs: ChatMessage[]) => void;
  onJobCompleted: (job: RepairJob) => void;
}

interface PendingBrushTarget {
  file?: File;
  imageUrl: string;
  objectUrl?: string;
  caption: string;
}

const REPAIR_MODES: { id: RepairMode; label: string; desc: string }[] = [
  { id: "dent_only", label: "Fix Dents Only", desc: "Keep original background" },
  { id: "showroom", label: "Fix + Showroom", desc: "Spyne studio backdrop" },
  { id: "full_detail", label: "Full Polish", desc: "Dent fix + clear coat shine" },
];

export function WhatsAppSimulator({
  samples,
  messages,
  activeProvider,
  activeJob,
  onMessagesChange,
  onJobCompleted,
}: WhatsAppSimulatorProps) {
  const [mode, setMode] = useState<RepairMode>("dent_only");
  const [textInput, setTextInput] = useState("");
  const [caption, setCaption] = useState("");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [brushTarget, setBrushTarget] = useState<PendingBrushTarget | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const brushInputRef = useRef<HTMLInputElement | null>(null);
  const chatBottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatBottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, loading]);

  const closeBrushModal = () => {
    if (brushTarget?.objectUrl) {
      URL.revokeObjectURL(brushTarget.objectUrl);
    }
    setBrushTarget(null);
  };

  const handleUploadFile = async (file: File, mask?: Blob | null, overrideCaption?: string) => {
    setErrorMsg(null);
    setLoading(true);
    try {
      const res = await uploadCarPhoto({
        file,
        mask: mask ?? undefined,
        mode,
        caption: overrideCaption ?? (caption || textInput),
        provider: activeProvider,
      });
      onMessagesChange(res.messages);
      onJobCompleted(res.job);
      setCaption("");
      setTextInput("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to process uploaded image.");
    } finally {
      setLoading(false);
    }
  };

  const handleBrushForActiveJob = async () => {
    if (!activeJob) return;
    setErrorMsg(null);
    try {
      const resp = await fetch(activeJob.before_url);
      if (!resp.ok) throw new Error("Failed loading original car photo.");
      const blob = await resp.blob();
      const file = new File([blob], `car_${activeJob.id}.png`, { type: blob.type || "image/png" });
      setBrushTarget({
        file,
        imageUrl: activeJob.before_url,
        caption: activeJob.caption || "Fill marked dent region",
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not open brush editor.");
    }
  };

  const handleSampleClick = async (sample: SampleCar) => {
    setErrorMsg(null);
    setLoading(true);
    try {
      const res = await uploadCarPhoto({
        sampleId: sample.id,
        mode,
        caption: sample.default_caption,
        provider: activeProvider,
      });
      onMessagesChange(res.messages);
      onJobCompleted(res.job);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to process sample image.");
    } finally {
      setLoading(false);
    }
  };

  const handleSendText = async (text: string, buttonId?: string) => {
    if (!text.trim() && !buttonId) return;
    setErrorMsg(null);
    setLoading(true);
    try {
      if (buttonId === "mode:dent_only") setMode("dent_only");
      if (buttonId === "mode:showroom") setMode("showroom");
      if (buttonId === "mode:full_detail") setMode("full_detail");

      const updated = await sendTextOrButton({ text, buttonId });
      onMessagesChange(updated);
      setTextInput("");

      // Refresh latest completed job if reprocess button ran
      if (buttonId?.startsWith("reprocess:")) {
        const latestImageMsg = [...updated].reverse().find((m) => m.direction === "outbound" && m.job_id && m.image_url);
        if (latestImageMsg?.job_id) {
          const res = await fetch(`/api/jobs/${latestImageMsg.job_id}`);
          if (res.ok) {
            onJobCompleted((await res.json()) as RepairJob);
          }
        }
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed sending message.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = async () => {
    setErrorMsg(null);
    const msgs = await resetMessages();
    onMessagesChange(msgs);
  };

  const formatTime = (iso: string) => {
    try {
      return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    } catch {
      return "";
    }
  };

  return (
    <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
      {/* Left: WhatsApp Bot Simulator Phone / Chat Column */}
      <div className="lg:col-span-7 flex flex-col overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-md">
        {/* WhatsApp Top Bar */}
        <div className="flex items-center justify-between bg-whatsapp-teal px-5 py-3.5 text-white">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-full bg-emerald-400/20 border border-emerald-300/30 font-bold text-emerald-100">
              SP
            </div>
            <div>
              <div className="flex items-center gap-1.5 font-semibold text-sm">
                Spyne Dent-Fix Bot
                <ShieldCheck className="h-4 w-4 text-emerald-300" />
              </div>
              <p className="text-xs text-emerald-100/80">
                WhatsApp Business AI · {loading ? "Inspecting & restoring car..." : "Online"}
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-lg bg-white/10 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-white/20"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Chat
          </button>
        </div>

        {/* Chat Thread with Drag & Drop */}
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragActive(true);
          }}
          onDragLeave={() => setDragActive(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragActive(false);
            const dropped = e.dataTransfer.files?.[0];
            if (dropped) void handleUploadFile(dropped);
          }}
          className={`whatsapp-wallpaper relative h-[560px] overflow-y-auto p-4 sm:p-5 space-y-3 ${
            dragActive ? "ring-4 ring-inset ring-emerald-500/60" : ""
          }`}
        >
          {dragActive && (
            <div className="absolute inset-0 z-20 flex items-center justify-center bg-emerald-950/50 backdrop-blur-sm text-white">
              <div className="rounded-2xl bg-slate-900/90 px-6 py-4 text-center shadow-xl">
                <ImagePlus className="mx-auto mb-2 h-8 w-8 text-emerald-400" />
                <p className="text-sm font-semibold">Drop dented car photo to repair</p>
              </div>
            </div>
          )}

          {messages.map((msg) => {
            const isInbound = msg.direction === "inbound";
            return (
              <motion.div
                key={msg.id}
                initial={{ opacity: 0, y: 6 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.18 }}
                className={`flex flex-col ${isInbound ? "items-end" : "items-start"}`}
              >
                <div
                  className={`max-w-[85%] rounded-2xl px-3.5 py-2.5 shadow-sm text-sm leading-relaxed ${
                    isInbound
                      ? "bg-whatsapp-bubbleOut text-slate-900 rounded-tr-sm"
                      : "bg-white text-slate-900 rounded-tl-sm"
                  }`}
                >
                  {msg.image_url && (
                    <img
                      src={msg.image_url}
                      alt={isInbound ? "Uploaded dented car" : "Repaired car preview"}
                      className="mb-2 max-h-64 w-full rounded-xl object-cover border border-slate-200/70"
                    />
                  )}
                  {msg.text && (
                    <p className="whitespace-pre-line text-[13.5px]">
                      {formatWhatsAppText(msg.text)}
                    </p>
                  )}
                  <div className="mt-1.5 flex items-center justify-between gap-3 text-[11px] text-slate-500">
                    {!isInbound && msg.image_url && msg.job_id ? (
                      <button
                        type="button"
                        onClick={async () => {
                          const res = await fetch(`/api/jobs/${msg.job_id}`);
                          if (res.ok) onJobCompleted((await res.json()) as RepairJob);
                        }}
                        className="font-semibold text-spyne-600 hover:underline"
                      >
                        Compare Before / After →
                      </button>
                    ) : (
                      <span />
                    )}
                    <span className="inline-flex items-center gap-1">
                      <span>{formatTime(msg.created_at)}</span>
                      {isInbound && <CheckCheck className="h-3.5 w-3.5 text-sky-500" />}
                    </span>
                  </div>
                </div>

                {msg.buttons.length > 0 && (
                  <div className="mt-1.5 flex flex-wrap gap-1.5 max-w-[85%]">
                    {msg.buttons.map((btn) => (
                      <button
                        key={btn.id}
                        type="button"
                        disabled={loading}
                        onClick={() => void handleSendText(btn.title, btn.id)}
                        className="rounded-xl border border-emerald-200 bg-white px-3 py-1.5 text-xs font-semibold text-whatsapp-teal shadow-sm transition hover:bg-emerald-50 disabled:opacity-50"
                      >
                        {btn.title}
                      </button>
                    ))}
                  </div>
                )}
              </motion.div>
            );
          })}

          {loading && (
            <div className="flex items-start">
              <div className="inline-flex items-center gap-2 rounded-2xl rounded-tl-sm bg-white px-4 py-2.5 text-xs font-medium text-slate-600 shadow-sm">
                <Loader2 className="h-4 w-4 animate-spin text-whatsapp-green" />
                Analyzing dents & rendering repaired car image...
              </div>
            </div>
          )}
          <div ref={chatBottomRef} />
        </div>

        {/* Error banner */}
        {errorMsg && (
          <div className="border-t border-rose-200 bg-rose-50 px-4 py-2 text-xs font-medium text-rose-700">
            {errorMsg}
          </div>
        )}

        {/* Composer Bar */}
        <div className="border-t border-slate-200 bg-slate-50 p-3 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-1.5">
              <span className="text-xs font-semibold text-slate-500">Mode:</span>
              {REPAIR_MODES.map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setMode(m.id)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium transition ${
                    mode === m.id
                      ? "bg-spyne-600 text-white shadow-sm"
                      : "bg-white text-slate-600 border border-slate-200 hover:bg-slate-100"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
            <input
              type="text"
              value={caption}
              onChange={(e) => setCaption(e.target.value)}
              placeholder="Optional photo caption..."
              className="w-full sm:w-52 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs text-slate-700 placeholder:text-slate-400 focus:border-spyne-500 focus:outline-none"
            />
          </div>

          <form
            onSubmit={(e) => {
              e.preventDefault();
              void handleSendText(textInput);
            }}
            className="flex items-center gap-2"
          >
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                const chosen = e.target.files?.[0];
                if (chosen) void handleUploadFile(chosen);
                e.target.value = "";
              }}
            />
            <input
              ref={brushInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => {
                const chosen = e.target.files?.[0];
                if (chosen) {
                  const objectUrl = URL.createObjectURL(chosen);
                  setBrushTarget({
                    file: chosen,
                    imageUrl: objectUrl,
                    objectUrl,
                    caption: caption || textInput,
                  });
                }
                e.target.value = "";
              }}
            />
            <button
              type="button"
              disabled={loading}
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-whatsapp-green px-3 py-2.5 text-xs font-semibold text-white shadow-sm transition hover:bg-whatsapp-teal disabled:opacity-50"
            >
              <Camera className="h-4 w-4" />
              Upload Photo
            </button>
            <button
              type="button"
              disabled={loading}
              onClick={() => brushInputRef.current?.click()}
              title="Pick a car photo and paint directly over dents to fill"
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2.5 text-xs font-semibold text-slate-700 shadow-sm transition hover:bg-slate-100 disabled:opacity-50"
            >
              <Paintbrush className="h-4 w-4 text-rose-500" />
              Mark &amp; Fill
            </button>
            <input
              type="text"
              value={textInput}
              onChange={(e) => setTextInput(e.target.value)}
              placeholder="Ask bot or add repair note..."
              className="w-full rounded-xl border border-slate-200 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:border-spyne-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={loading || !textInput.trim()}
              aria-label="Send message"
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-spyne-600 text-white shadow-sm transition hover:bg-spyne-700 disabled:opacity-40"
            >
              <Send className="h-4 w-4" />
            </button>
          </form>
        </div>
      </div>

      {/* Right Column: Sample Presets + Live Before/After Inspector */}
      <div className="lg:col-span-5 space-y-6">
        {/* 1-Click Sample Cars */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-slate-900">1-Click Sample Dented Cars</h2>
              <p className="text-xs text-slate-500">Test the WhatsApp bot immediately with real damaged vehicles</p>
            </div>
            <Sparkles className="h-4 w-4 text-spyne-600" />
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {samples.map((sample) => (
              <button
                key={sample.id}
                type="button"
                disabled={loading}
                onClick={() => void handleSampleClick(sample)}
                className="group overflow-hidden rounded-xl border border-slate-200 bg-slate-50 text-left transition hover:border-spyne-500 hover:bg-white hover:shadow-md disabled:opacity-50"
              >
                <div className="aspect-[4/3] w-full overflow-hidden bg-slate-200">
                  <img
                    src={sample.before_url}
                    alt={sample.title}
                    className="h-full w-full object-cover transition duration-300 group-hover:scale-105"
                  />
                </div>
                <div className="p-3">
                  <p className="text-xs font-semibold text-slate-900 line-clamp-1">{sample.title}</p>
                  <p className="mt-0.5 text-xs text-slate-500 line-clamp-2">{sample.subtitle}</p>
                </div>
              </button>
            ))}
          </div>
        </div>

        {/* Interactive Before/After Comparison + Damage Breakdown */}
        <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-slate-900">Before / After Comparison</h2>
              <p className="text-xs text-slate-500">
                Drag slider across the vehicle to inspect repaired bodywork
              </p>
            </div>
            <div className="flex items-center gap-2">
              {activeJob && (
                <button
                  type="button"
                  disabled={loading}
                  onClick={() => void handleBrushForActiveJob()}
                  className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1 text-xs font-semibold text-slate-700 hover:bg-slate-50 disabled:opacity-50"
                >
                  <Paintbrush className="h-3.5 w-3.5 text-rose-500" />
                  Brush &amp; Re-Fill
                </button>
              )}
              {activeJob?.provider_used && (
                <span className="rounded-full bg-spyne-50 px-2.5 py-1 text-xs font-semibold text-spyne-700">
                  {activeJob.provider_used.toUpperCase()}
                </span>
              )}
            </div>
          </div>

          {activeJob?.after_url ? (
            <div className="space-y-4">
              <BeforeAfterSlider
                beforeUrl={activeJob.before_url}
                afterUrl={activeJob.after_url}
                downloadName={`spyne_repaired_${activeJob.id}.jpg`}
              />

              {activeJob.damage_report && (
                <div className="rounded-xl border border-slate-100 bg-slate-50 p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-slate-900">
                      {activeJob.damage_report.vehicle_summary}
                    </span>
                    <div className="flex items-center gap-2 text-xs text-slate-600">
                      <span className="inline-flex items-center gap-1 rounded-md bg-white px-2 py-0.5 border border-slate-200 font-medium">
                        <Clock className="h-3 w-3 text-slate-400" />
                        {activeJob.damage_report.estimated_repair_hours}
                      </span>
                      <span className="inline-flex items-center gap-1 rounded-md bg-emerald-50 px-2 py-0.5 border border-emerald-200 font-semibold text-emerald-700">
                        {activeJob.damage_report.estimated_cost_range}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1.5">
                    {activeJob.damage_report.zones.map((z, idx) => (
                      <div
                        key={`${z.area}-${idx}`}
                        className="flex items-start gap-2 rounded-lg bg-white px-3 py-2 border border-slate-200/70"
                      >
                        <Wrench className="mt-0.5 h-3.5 w-3.5 shrink-0 text-spyne-600" />
                        <div className="text-xs">
                          <span className="font-semibold text-slate-900">{z.area}</span>
                          <span className="mx-1.5 text-slate-300">•</span>
                          <span className="uppercase tracking-wide font-semibold text-amber-700">
                            {z.damage_type} ({z.severity})
                          </span>
                          <p className="mt-0.5 text-slate-600">{z.description}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex aspect-[4/3] flex-col items-center justify-center rounded-2xl border-2 border-dashed border-slate-200 bg-slate-50 p-6 text-center">
              <Camera className="mb-2 h-8 w-8 text-slate-400" />
              <p className="text-sm font-semibold text-slate-700">No repair preview yet</p>
              <p className="mt-1 max-w-xs text-xs text-slate-500">
                Upload a car photo in the WhatsApp Simulator or click a sample vehicle above to preview dent removal.
              </p>
            </div>
          )}
        </div>
      </div>

      {brushTarget && (
        <DentMaskModal
          imageUrl={brushTarget.imageUrl}
          onCancel={closeBrushModal}
          onSubmit={(maskBlob) => {
            const target = brushTarget;
            closeBrushModal();
            if (target.file) {
              void handleUploadFile(target.file, maskBlob, target.caption);
            }
          }}
        />
      )}
    </div>
  );
}

function formatWhatsAppText(text: string) {
  const parts = text.split(/(\*[^*\n]+\*)/g);
  return parts.map((part, index) => {
    if (part.startsWith("*") && part.endsWith("*") && part.length > 2) {
      return (
        <strong key={index} className="font-semibold text-slate-950">
          {part.slice(1, -1)}
        </strong>
      );
    }
    return part;
  });
}
