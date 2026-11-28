import { useState } from "react";
import { Clock, Layers, MessageSquare, Wrench } from "lucide-react";

import type { RepairJob } from "../types";
import { BeforeAfterSlider } from "./BeforeAfterSlider";

interface JobGalleryProps {
  jobs: RepairJob[];
}

export function JobGallery({ jobs }: JobGalleryProps) {
  const [sourceFilter, setSourceFilter] = useState<"all" | "simulator" | "whatsapp">("all");
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const filtered = jobs.filter((job) => (sourceFilter === "all" ? true : job.source === sourceFilter));
  const selected = filtered.find((j) => j.id === selectedId) ?? filtered[0] ?? null;

  return (
    <div className="grid grid-cols-1 items-start gap-6 lg:grid-cols-12">
      {/* Left list of jobs */}
      <div className="lg:col-span-5 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-slate-900">Repair History</h2>
            <p className="text-xs text-slate-500">{filtered.length} processed car photos</p>
          </div>
          <div className="flex rounded-xl bg-slate-100 p-1">
            {(["all", "simulator", "whatsapp"] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setSourceFilter(tab)}
                className={`rounded-lg px-2.5 py-1 text-xs font-semibold capitalize transition ${
                  sourceFilter === tab ? "bg-white text-slate-900 shadow-sm" : "text-slate-600 hover:text-slate-900"
                }`}
              >
                {tab}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-200 p-8 text-center text-xs text-slate-500">
            No car repair jobs recorded yet. Upload a vehicle photo in the WhatsApp Simulator tab.
          </div>
        ) : (
          <div className="space-y-2.5 max-h-[560px] overflow-y-auto pr-1">
            {filtered.map((job) => {
              const active = selected?.id === job.id;
              return (
                <button
                  key={job.id}
                  type="button"
                  onClick={() => setSelectedId(job.id)}
                  className={`flex w-full items-center gap-3 rounded-xl border p-2.5 text-left transition ${
                    active
                      ? "border-spyne-500 bg-spyne-50/50 shadow-sm"
                      : "border-slate-200 bg-white hover:bg-slate-50"
                  }`}
                >
                  <img
                    src={job.after_url || job.before_url}
                    alt={job.damage_report?.vehicle_summary || "Car repair job"}
                    className="h-16 w-20 shrink-0 rounded-lg object-cover bg-slate-200"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs font-bold text-slate-900">
                        {job.damage_report?.vehicle_summary || "Car Photo"}
                      </span>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold uppercase ${
                          job.status === "completed"
                            ? "bg-emerald-100 text-emerald-700"
                            : job.status === "failed"
                              ? "bg-rose-100 text-rose-700"
                              : "bg-amber-100 text-amber-700"
                        }`}
                      >
                        {job.status}
                      </span>
                    </div>
                    <p className="mt-1 truncate text-xs text-slate-500">
                      {job.caption || `Mode: ${job.mode}`}
                    </p>
                    <div className="mt-1.5 flex items-center gap-2 text-[11px] text-slate-400">
                      <span className="inline-flex items-center gap-1">
                        <MessageSquare className="h-3 w-3" />
                        {job.source}
                      </span>
                      <span>•</span>
                      <span>{job.provider_used?.toUpperCase() || job.provider_requested.toUpperCase()}</span>
                      {job.latency_ms && (
                        <>
                          <span>•</span>
                          <span>{(job.latency_ms / 1000).toFixed(1)}s</span>
                        </>
                      )}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Right detail pane */}
      <div className="lg:col-span-7 rounded-2xl border border-slate-200 bg-white p-5 shadow-sm">
        {selected ? (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-base font-bold text-slate-900">
                  {selected.damage_report?.vehicle_summary || `Repair Job #${selected.id}`}
                </h3>
                <p className="text-xs text-slate-500">
                  Sender: {selected.sender_id} · Mode: {selected.mode} · Engine:{" "}
                  {selected.provider_used?.toUpperCase() || "pending"}
                </p>
              </div>
              {selected.damage_report && (
                <div className="flex items-center gap-2 text-xs">
                  <span className="inline-flex items-center gap-1 rounded-lg bg-slate-100 px-2.5 py-1 font-medium text-slate-700">
                    <Clock className="h-3.5 w-3.5 text-slate-500" />
                    {selected.damage_report.estimated_repair_hours}
                  </span>
                  <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-semibold text-emerald-700 border border-emerald-200">
                    {selected.damage_report.estimated_cost_range}
                  </span>
                </div>
              )}
            </div>

            {selected.after_url ? (
              <BeforeAfterSlider
                beforeUrl={selected.before_url}
                afterUrl={selected.after_url}
                downloadName={`spyne_repaired_${selected.id}.jpg`}
              />
            ) : (
              <img
                src={selected.before_url}
                alt="Pending car"
                className="aspect-[4/3] w-full rounded-2xl object-cover"
              />
            )}

            {selected.damage_report && (
              <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 space-y-3">
                <div className="flex items-center gap-2 text-xs font-bold text-slate-900">
                  <Layers className="h-4 w-4 text-spyne-600" />
                  Inspection Breakdown
                </div>
                <p className="text-xs text-slate-600">{selected.damage_report.repair_notes}</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                  {selected.damage_report.zones.map((zone, idx) => (
                    <div
                      key={`${zone.area}-${idx}`}
                      className="rounded-lg border border-slate-200 bg-white p-3 text-xs"
                    >
                      <div className="flex items-center gap-1.5 font-semibold text-slate-900">
                        <Wrench className="h-3.5 w-3.5 text-spyne-600" />
                        {zone.area}
                      </div>
                      <p className="mt-1 text-[11px] font-semibold uppercase text-amber-700">
                        {zone.damage_type} · {zone.severity}
                      </p>
                      <p className="mt-1 text-slate-600">{zone.description}</p>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        ) : (
          <div className="flex h-80 items-center justify-center text-sm text-slate-500">
            Select a repair job to inspect before/after comparison.
          </div>
        )}
      </div>
    </div>
  );
}
