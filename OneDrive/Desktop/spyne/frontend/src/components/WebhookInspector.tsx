import { useState } from "react";
import { CheckCircle2, Lock, RefreshCw, Send, ShieldAlert, Webhook } from "lucide-react";

import { runWebhookTest, updateProviderPreference } from "../api/client";
import type { ProviderPreference, ProviderStatus, WebhookEvent } from "../types";

interface WebhookInspectorProps {
  providerStatus: ProviderStatus | null;
  events: WebhookEvent[];
  onProviderChange: (status: ProviderStatus) => void;
  onRefreshEvents: () => void;
}

const PROVIDERS: { id: ProviderPreference; label: string; desc: string }[] = [
  { id: "auto", label: "Auto Router", desc: "Nemotron -> Gemini -> Qwen -> OpenAI -> Demo" },
  { id: "gemini", label: "Google Gemini", desc: "Gemini Vision + Search + Image Edit" },
  { id: "nemotron", label: "NVIDIA Nemotron", desc: "Nemotron-VL Inspection + Local Fill" },
  { id: "openai", label: "OpenAI", desc: "gpt-4o-mini + gpt-image-1.5" },
  { id: "qwen", label: "Alibaba Qwen", desc: "Qwen-VL Inspection + Local Fill" },
  { id: "demo", label: "Local Demo", desc: "Offline samples + HSV Paint Fill" },
];

export function WebhookInspector({
  providerStatus,
  events,
  onProviderChange,
  onRefreshEvents,
}: WebhookInspectorProps) {
  const [testText, setTestText] = useState("Hi, can you fix the dents on my car?");
  const [validSig, setValidSig] = useState(true);
  const [testResult, setTestResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  const handleSelectProvider = async (pref: ProviderPreference) => {
    const updated = await updateProviderPreference(pref);
    onProviderChange(updated);
  };

  const handleTriggerTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const res = await runWebhookTest({
        senderId: "+15550199999",
        text: testText,
        includeValidSignature: validSig,
      });
      setTestResult(
        `HTTP ${res.status_code} · Signature ${res.signature_valid ? "Valid" : "Rejected (403)"} · Queued: ${res.queued_jobs}`,
      );
      onRefreshEvents();
    } catch (err) {
      setTestResult(err instanceof Error ? err.message : "Test failed");
    } finally {
      setTesting(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Provider & WhatsApp Readiness */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-6 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <div>
            <h2 className="text-base font-bold text-slate-900">AI Dent-Repair Engine Routing</h2>
            <p className="text-xs text-slate-500">
              Switch active image-restoration backend without restarting the server
            </p>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {PROVIDERS.map((p) => {
              const active = providerStatus?.active_preference === p.id;
              return (
                <button
                  key={p.id}
                  type="button"
                  onClick={() => void handleSelectProvider(p.id)}
                  className={`rounded-xl border p-3 text-left transition ${
                    active
                      ? "border-spyne-600 bg-spyne-50/70 shadow-sm"
                      : "border-slate-200 bg-white hover:bg-slate-50"
                  }`}
                >
                  <div className="text-xs font-bold text-slate-900">{p.label}</div>
                  <div className="mt-0.5 text-xs text-slate-500">{p.desc}</div>
                </button>
              );
            })}
          </div>

          <div className="grid grid-cols-2 gap-2.5 pt-2 text-xs">
            <StatusBadge
              label="Gemini API Key"
              configured={Boolean(providerStatus?.gemini_configured)}
              detail={providerStatus?.gemini_image_model || "gemini-2.5-flash-image"}
            />
            <StatusBadge
              label="OpenAI API Key"
              configured={Boolean(providerStatus?.openai_configured)}
              detail={providerStatus?.openai_image_model || "gpt-image-1.5"}
            />
            <StatusBadge
              label="NVIDIA Nemotron Key"
              configured={Boolean(providerStatus?.nemotron_configured)}
              detail="nemotron-3.5-super-vl"
            />
            <StatusBadge
              label="WhatsApp Cloud API"
              configured={Boolean(providerStatus?.whatsapp_outbound_configured)}
              detail={providerStatus?.whatsapp_graph_version || "v26.0"}
            />
            <StatusBadge
              label="HMAC Signature Guard"
              configured={Boolean(providerStatus?.whatsapp_signature_enforced)}
              detail={providerStatus?.whatsapp_signature_enforced ? "Enforced" : "Local Dev Unsigned"}
            />
          </div>
        </div>

        {/* Signed Webhook Test Bench */}
        <div className="lg:col-span-6 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-base font-bold text-slate-900">Meta Webhook Signature Tester</h2>
              <p className="text-xs text-slate-500">
                Endpoint: <code className="rounded bg-slate-100 px-1.5 py-0.5">GET / POST /api/webhook/whatsapp</code>
              </p>
            </div>
            <Webhook className="h-5 w-5 text-spyne-600" />
          </div>

          <div className="space-y-3">
            <input
              type="text"
              value={testText}
              onChange={(e) => setTestText(e.target.value)}
              className="w-full rounded-xl border border-slate-200 px-3.5 py-2 text-sm focus:border-spyne-500 focus:outline-none"
              placeholder="Simulated WhatsApp user message..."
            />

            <label className="flex items-center gap-2 text-xs font-medium text-slate-700 cursor-pointer">
              <input
                type="checkbox"
                checked={validSig}
                onChange={(e) => setValidSig(e.target.checked)}
                className="h-4 w-4 rounded border-slate-300 text-spyne-600"
              />
              Attach valid <code className="rounded bg-slate-100 px-1">X-Hub-Signature-256</code> HMAC header (uncheck to test 403 rejection)
            </label>

            <div className="flex flex-wrap items-center gap-3">
              <button
                type="button"
                disabled={testing}
                onClick={() => void handleTriggerTest()}
                className="inline-flex items-center gap-1.5 rounded-xl bg-spyne-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition hover:bg-spyne-700 disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                Dispatch Test Webhook
              </button>
              {testResult && (
                <span className="rounded-lg bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-800">
                  {testResult}
                </span>
              )}
            </div>
          </div>

          <div className="rounded-xl border border-slate-200 bg-slate-50 p-3.5 text-xs text-slate-600 space-y-1">
            <p className="font-semibold text-slate-800">Connecting Real WhatsApp (Meta Cloud API):</p>
            <p>1. Set <code className="bg-white px-1 rounded">WHATSAPP_VERIFY_TOKEN</code>, <code className="bg-white px-1 rounded">WHATSAPP_APP_SECRET</code>, <code className="bg-white px-1 rounded">WHATSAPP_ACCESS_TOKEN</code>, and <code className="bg-white px-1 rounded">WHATSAPP_PHONE_NUMBER_ID</code> in <code className="bg-white px-1 rounded">backend/.env</code>.</p>
            <p>2. Expose port <code className="bg-white px-1 rounded">8000</code> via ngrok/Cloudflare Tunnel and point Meta Webhook URL to <code className="bg-white px-1 rounded">https://&lt;tunnel&gt;/api/webhook/whatsapp</code>.</p>
          </div>
        </div>
      </div>

      {/* Webhook Event Trace Log */}
      <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-3">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-bold text-slate-900">Recent Webhook & Outbound API Events</h3>
            <p className="text-xs text-slate-500">Sensitive authorization headers are automatically redacted</p>
          </div>
          <button
            type="button"
            onClick={onRefreshEvents}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>

        {events.length === 0 ? (
          <p className="py-6 text-center text-xs text-slate-500">
            No webhook events logged yet. Click &quot;Dispatch Test Webhook&quot; above to inspect a Meta Cloud API trace.
          </p>
        ) : (
          <div className="space-y-2.5 max-h-[420px] overflow-y-auto">
            {events.map((evt) => (
              <details
                key={evt.id}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-3 text-xs"
              >
                <summary className="flex cursor-pointer flex-wrap items-center justify-between gap-2 font-medium text-slate-800">
                  <div className="flex items-center gap-2">
                    <span
                      className={`rounded-md px-2 py-0.5 text-[11px] font-bold uppercase ${
                        evt.status_code >= 200 && evt.status_code < 300
                          ? "bg-emerald-100 text-emerald-700"
                          : "bg-rose-100 text-rose-700"
                      }`}
                    >
                      {evt.status_code}
                    </span>
                    <span className="uppercase font-semibold text-slate-600">{evt.direction}</span>
                    <span className="font-mono text-slate-900">{evt.endpoint}</span>
                    {evt.signature_valid !== null && (
                      <span
                        className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 text-[11px] ${
                          evt.signature_valid
                            ? "bg-emerald-50 text-emerald-700"
                            : "bg-rose-50 text-rose-700"
                        }`}
                      >
                        <Lock className="h-3 w-3" />
                        {evt.signature_valid ? "HMAC Valid" : "HMAC Invalid"}
                      </span>
                    )}
                  </div>
                  <span className="text-slate-400">
                    {new Date(evt.created_at).toLocaleString()}
                  </span>
                </summary>
                <pre className="mt-3 overflow-x-auto rounded-lg bg-slate-900 p-3 text-[11px] text-slate-100">
                  {JSON.stringify({ headers: evt.headers, payload: evt.payload }, null, 2)}
                </pre>
              </details>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

function StatusBadge({ label, configured, detail }: { label: string; configured: boolean; detail: string }) {
  return (
    <div className="flex items-start gap-2 rounded-xl border border-slate-200 bg-slate-50 p-2.5">
      {configured ? (
        <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-600" />
      ) : (
        <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
      )}
      <div className="min-w-0">
        <p className="font-semibold text-slate-800 truncate">{label}</p>
        <p className="text-[11px] text-slate-500 truncate">{configured ? detail : "Not set (optional)"}</p>
      </div>
    </div>
  );
}
