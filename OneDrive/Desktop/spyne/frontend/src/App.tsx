import { useCallback, useEffect, useState } from "react";
import { Car, Images, MessageCircle, Webhook } from "lucide-react";

import {
  fetchJobs,
  fetchMessages,
  fetchProviderStatus,
  fetchSamples,
  fetchWebhookEvents,
} from "./api/client";
import { JobGallery } from "./components/JobGallery";
import { WebhookInspector } from "./components/WebhookInspector";
import { WhatsAppSimulator } from "./components/WhatsAppSimulator";
import type { ChatMessage, ProviderStatus, RepairJob, SampleCar, WebhookEvent } from "./types";

type ActiveTab = "simulator" | "gallery" | "webhooks";

export function App() {
  const [tab, setTab] = useState<ActiveTab>("simulator");
  const [samples, setSamples] = useState<SampleCar[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [jobs, setJobs] = useState<RepairJob[]>([]);
  const [activeJob, setActiveJob] = useState<RepairJob | null>(null);
  const [providerStatus, setProviderStatus] = useState<ProviderStatus | null>(null);
  const [events, setEvents] = useState<WebhookEvent[]>([]);
  const [backendError, setBackendError] = useState<string | null>(null);

  const loadInitial = useCallback(async () => {
    try {
      const [s, m, j, p, e] = await Promise.all([
        fetchSamples(),
        fetchMessages(),
        fetchJobs(),
        fetchProviderStatus(),
        fetchWebhookEvents(),
      ]);
      setSamples(s);
      setMessages(m);
      setJobs(j);
      setActiveJob(j.find((item) => item.after_url) ?? null);
      setProviderStatus(p);
      setEvents(e);
      setBackendError(null);
    } catch (err) {
      setBackendError(err instanceof Error ? err.message : "Backend API unreachable on port 8000.");
    }
  }, []);

  useEffect(() => {
    void loadInitial();
  }, [loadInitial]);

  const refreshEvents = async () => {
    setEvents(await fetchWebhookEvents());
  };

  const handleJobCompleted = (job: RepairJob) => {
    setActiveJob(job);
    setJobs((prev) => [job, ...prev.filter((item) => item.id !== job.id)]);
  };

  const engineLabel = providerStatus
    ? providerStatus.active_preference === "auto"
      ? providerStatus.nemotron_configured
        ? "Auto · Nemotron Ready"
        : providerStatus.gemini_configured
          ? "Auto · Gemini Ready"
          : providerStatus.qwen_configured
            ? "Auto · Qwen Ready"
            : providerStatus.openai_configured
              ? "Auto · OpenAI Ready"
              : "Auto · Demo Engine"
      : `${providerStatus.active_preference.toUpperCase()} Mode`
    : "Connecting...";

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      {/* Header */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-spyne-600 to-emerald-600 text-white shadow-sm">
              <Car className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-900">
                Spyne WhatsApp Dent-Fix Studio
              </h1>
              <p className="text-xs text-slate-500">
                AI Before/After Car Body Restoration & Meta Cloud API Bot
              </p>
            </div>
          </div>

          <nav className="flex items-center gap-1.5 rounded-xl bg-slate-100 p-1">
            <TabButton
              active={tab === "simulator"}
              onClick={() => setTab("simulator")}
              icon={<MessageCircle className="h-4 w-4" />}
              label="WhatsApp Simulator"
            />
            <TabButton
              active={tab === "gallery"}
              onClick={() => {
                setTab("gallery");
                void fetchJobs().then(setJobs);
              }}
              icon={<Images className="h-4 w-4" />}
              label={`Repair Gallery (${jobs.length})`}
            />
            <TabButton
              active={tab === "webhooks"}
              onClick={() => {
                setTab("webhooks");
                void refreshEvents();
              }}
              icon={<Webhook className="h-4 w-4" />}
              label="Webhook & AI Console"
            />
          </nav>

          <div className="hidden md:flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700">
            <span className="h-2 w-2 rounded-full bg-emerald-500" />
            {engineLabel}
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-7xl px-4 py-6 sm:px-6">
        {backendError && (
          <div className="mb-5 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs font-medium text-amber-800">
            Backend notice: {backendError} Make sure FastAPI is running (`uv run uvicorn app.main:app --reload`).
          </div>
        )}

        {tab === "simulator" && (
          <WhatsAppSimulator
            samples={samples}
            messages={messages}
            activeProvider={providerStatus?.active_preference ?? "auto"}
            activeJob={activeJob}
            onMessagesChange={setMessages}
            onJobCompleted={handleJobCompleted}
          />
        )}

        {tab === "gallery" && <JobGallery jobs={jobs} />}

        {tab === "webhooks" && (
          <WebhookInspector
            providerStatus={providerStatus}
            events={events}
            onProviderChange={setProviderStatus}
            onRefreshEvents={() => void refreshEvents()}
          />
        )}
      </main>
    </div>
  );
}

function TabButton({
  active,
  onClick,
  icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
        active ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
      }`}
    >
      {icon}
      {label}
    </button>
  );
}

export default App;
