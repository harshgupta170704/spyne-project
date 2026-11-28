export type RepairMode = "dent_only" | "showroom" | "full_detail";
export type ProviderPreference = "auto" | "gemini" | "openai" | "qwen" | "nemotron" | "demo";
export type JobStatus = "pending" | "inspecting" | "repairing" | "completed" | "failed";

export interface DamageZone {
  area: string;
  damage_type: string;
  severity: string;
  description: string;
}

export interface DamageReport {
  vehicle_summary: string;
  overall_severity: string;
  estimated_repair_hours: string;
  estimated_cost_range: string;
  repair_notes: string;
  zones: DamageZone[];
}

export interface QuickReplyButton {
  id: string;
  title: string;
}

export interface RepairJob {
  id: string;
  source: string;
  sender_id: string;
  mode: RepairMode;
  provider_requested: string;
  provider_used: string | null;
  status: JobStatus;
  caption: string;
  before_url: string;
  after_url: string | null;
  damage_report: DamageReport | null;
  error_message: string | null;
  latency_ms: number | null;
  created_at: string;
  updated_at: string;
}

export interface ChatMessage {
  id: string;
  sender_id: string;
  direction: "inbound" | "outbound";
  msg_type: string;
  text: string;
  image_url: string | null;
  job_id: string | null;
  buttons: QuickReplyButton[];
  created_at: string;
}

export interface SampleCar {
  id: string;
  title: string;
  subtitle: string;
  vehicle_summary: string;
  before_url: string;
  default_caption: string;
}

export interface ProviderStatus {
  active_preference: ProviderPreference;
  allow_demo_fallback: boolean;
  gemini_configured: boolean;
  gemini_image_model: string;
  openai_configured: boolean;
  openai_image_model: string;
  qwen_configured?: boolean;
  nemotron_configured?: boolean;
  whatsapp_outbound_configured: boolean;
  whatsapp_signature_enforced: boolean;
  whatsapp_graph_version: string;
}

export interface WebhookEvent {
  id: string;
  direction: string;
  endpoint: string;
  status_code: number;
  signature_valid: boolean | null;
  headers: Record<string, unknown>;
  payload: Record<string, unknown>;
  created_at: string;
}
