import type {
  ChatMessage,
  ProviderPreference,
  ProviderStatus,
  RepairJob,
  RepairMode,
  SampleCar,
  WebhookEvent,
} from "../types";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      // ignore non-JSON error bodies
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export async function fetchSamples(): Promise<SampleCar[]> {
  return parseJson(await fetch("/api/simulator/samples"));
}

export async function fetchMessages(senderId = "demo-user-1"): Promise<ChatMessage[]> {
  return parseJson(await fetch(`/api/simulator/messages?sender_id=${encodeURIComponent(senderId)}`));
}

export async function resetMessages(senderId = "demo-user-1"): Promise<ChatMessage[]> {
  const data = await parseJson<{ messages: ChatMessage[] }>(
    await fetch(`/api/simulator/messages?sender_id=${encodeURIComponent(senderId)}`, {
      method: "DELETE",
    }),
  );
  return data.messages;
}

export async function sendTextOrButton(params: {
  senderId?: string;
  text: string;
  buttonId?: string;
}): Promise<ChatMessage[]> {
  return parseJson(
    await fetch("/api/simulator/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sender_id: params.senderId ?? "demo-user-1",
        text: params.text,
        button_id: params.buttonId ?? null,
      }),
    }),
  );
}

export async function uploadCarPhoto(params: {
  file?: File;
  sampleId?: string;
  mask?: Blob;
  mode: RepairMode;
  caption: string;
  provider?: ProviderPreference;
  senderId?: string;
}): Promise<{ job: RepairJob; messages: ChatMessage[] }> {
  const form = new FormData();
  form.append("sender_id", params.senderId ?? "demo-user-1");
  form.append("mode", params.mode);
  form.append("caption", params.caption);
  if (params.provider) {
    form.append("provider", params.provider);
  }
  if (params.file) {
    form.append("file", params.file);
  } else if (params.sampleId) {
    form.append("sample_id", params.sampleId);
  }
  if (params.mask) {
    form.append("mask", params.mask, "dent_mask.png");
  }

  return parseJson(
    await fetch("/api/simulator/upload", {
      method: "POST",
      body: form,
    }),
  );
}

export async function fetchJobs(): Promise<RepairJob[]> {
  return parseJson(await fetch("/api/jobs"));
}

export async function fetchProviderStatus(): Promise<ProviderStatus> {
  return parseJson(await fetch("/api/providers"));
}

export async function updateProviderPreference(provider: ProviderPreference): Promise<ProviderStatus> {
  return parseJson(
    await fetch("/api/providers", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ provider }),
    }),
  );
}

export async function fetchWebhookEvents(): Promise<WebhookEvent[]> {
  return parseJson(await fetch("/api/webhooks/events"));
}

export async function runWebhookTest(params: {
  senderId: string;
  text: string;
  includeValidSignature: boolean;
}): Promise<{ status_code: number; signature_valid: boolean; queued_jobs: number; event: WebhookEvent }> {
  return parseJson(
    await fetch("/api/simulator/webhook-test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        sender_id: params.senderId,
        text: params.text,
        include_valid_signature: params.includeValidSignature,
      }),
    }),
  );
}
