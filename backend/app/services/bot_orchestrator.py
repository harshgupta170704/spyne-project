"""Shared conversation & dent-repair orchestrator for WhatsApp webhooks and Web Simulator."""

import logging
import time
import uuid

from app.config import Settings
from app.db import Database
from app.schemas import (
    ChatMessageResponse,
    DamageReport,
    JobStatus,
    ProviderPreference,
    QuickReplyButton,
    RepairJobResponse,
    RepairMode,
)
from app.security import safe_storage_path, sanitize_caption, sanitize_sender_id
from app.services.ai.registry import RepairRouter
from app.services.image_utils import (
    ImageValidationError,
    compute_sha256,
    validate_and_normalize_image,
    validate_and_normalize_mask,
)
from app.services.whatsapp_client import WhatsAppClient


logger = logging.getLogger(__name__)

MODE_BUTTONS = [
    QuickReplyButton(id="mode:dent_only", title="Fix Dents Only"),
    QuickReplyButton(id="mode:showroom", title="Fix + Showroom"),
    QuickReplyButton(id="mode:full_detail", title="Full Paint Polish"),
]

MODE_LABELS = {
    RepairMode.DENT_ONLY: "Dent & Scratch Removal (Original Backdrop)",
    RepairMode.SHOWROOM: "Dent Fix + Spyne Showroom Studio",
    RepairMode.FULL_DETAIL: "Dent Fix + Full Paint Detailing",
}


class BotOrchestrator:
    """Coordinates inbound messages, AI dent restoration, storage, and WhatsApp/simulator replies."""

    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        router: RepairRouter,
        whatsapp: WhatsAppClient,
    ) -> None:
        self.settings = settings
        self.db = db
        self.router = router
        self.whatsapp = whatsapp
        (self.settings.storage_dir / "before").mkdir(parents=True, exist_ok=True)
        (self.settings.storage_dir / "after").mkdir(parents=True, exist_ok=True)

    async def ensure_welcome_thread(self, sender_id: str) -> list[ChatMessageResponse]:
        """Seed an onboarding message when a simulator conversation starts empty."""
        sender = sanitize_sender_id(sender_id)
        messages = await self.db.list_chat_messages(sender)
        if not messages:
            welcome = (
                "Welcome to *Spyne Dent-Fix Studio*!\n\n"
                "Send a photo of any dented or scratched car and I will inspect the body damage "
                "and show you how it looks *after* dent repair.\n\n"
                "Choose a preview style below or upload a photo anytime:"
            )
            await self.db.add_chat_message(
                sender_id=sender,
                direction="outbound",
                msg_type="interactive",
                text=welcome,
                buttons=MODE_BUTTONS,
            )
            messages = await self.db.list_chat_messages(sender)
        return messages

    def _format_repair_caption(self, report: DamageReport, provider_used: str, mode: RepairMode) -> str:
        zones_text = "\n".join(
            f"- {z.area} ({z.damage_type}, {z.severity}): {z.description}"
            for z in report.zones[:3]
        )
        return (
            f"*After Dent Repair Preview* ({MODE_LABELS[mode]})\n"
            f"Vehicle: {report.vehicle_summary}\n"
            f"Severity: {report.overall_severity.title()} | Est. Time: {report.estimated_repair_hours} | Est. Range: {report.estimated_cost_range}\n\n"
            f"*Detected Damage Fixed:*\n{zones_text or '- Surface paint imperfections restored'}\n\n"
            f"Notes: {report.repair_notes}\n"
            f"Engine: {provider_used.upper()}"
        )

    async def _reply_text(
        self,
        sender_id: str,
        text: str,
        *,
        source: str,
        buttons: list[QuickReplyButton] | None = None,
        job_id: str | None = None,
    ) -> ChatMessageResponse:
        msg_type = "interactive" if buttons else "text"
        saved = await self.db.add_chat_message(
            sender_id=sender_id,
            direction="outbound",
            msg_type=msg_type,
            text=text,
            job_id=job_id,
            buttons=buttons or [],
        )
        if source == "whatsapp" and self.whatsapp.settings.whatsapp_outbound_configured:
            try:
                if buttons:
                    await self.whatsapp.send_interactive_buttons(sender_id, text, buttons)
                else:
                    await self.whatsapp.send_text_message(sender_id, text)
            except Exception as exc:
                logger.warning("Failed sending WhatsApp outbound text to %s: %s", sender_id, exc)
        return saved

    async def handle_text_or_button(
        self,
        *,
        sender_id: str,
        text: str,
        button_id: str | None = None,
        source: str = "simulator",
        provider_override: ProviderPreference | None = None,
    ) -> list[ChatMessageResponse]:
        """Process inbound text commands or quick-reply button clicks."""
        sender = sanitize_sender_id(sender_id)
        clean_text = sanitize_caption(text, max_length=400)
        await self.db.add_chat_message(
            sender_id=sender,
            direction="inbound",
            msg_type="interactive" if button_id else "text",
            text=clean_text,
        )

        # Handle mode selection buttons
        if button_id and button_id.startswith("mode:"):
            mode_val = button_id.split(":", 1)[1]
            try:
                chosen_mode = RepairMode(mode_val)
            except ValueError:
                chosen_mode = RepairMode.DENT_ONLY
            await self.db.set_user_mode(sender, chosen_mode)
            reply = (
                f"Mode updated to *{MODE_LABELS[chosen_mode]}*.\n"
                "Now upload or take a photo of the dented car!"
            )
            await self._reply_text(sender, reply, source=source)
            return await self.db.list_chat_messages(sender)

        # Handle one-tap reprocess on an existing job (e.g. "Try Showroom")
        if button_id and button_id.startswith("reprocess:"):
            parts = button_id.split(":")
            if len(parts) == 3:
                _, job_id, target_mode = parts
                before_path = await self.db.get_job_before_path(job_id)
                if before_path:
                    try:
                        mode_enum = RepairMode(target_mode)
                        raw_bytes = safe_storage_path(self.settings.storage_dir / "before", before_path).read_bytes()
                        await self.process_image_bytes(
                            raw_bytes=raw_bytes,
                            sender_id=sender,
                            mode=mode_enum,
                            caption=f"Re-rendered in {MODE_LABELS[mode_enum]}",
                            source=source,
                            provider_override=provider_override,
                            record_inbound_image=False,
                        )
                        return await self.db.list_chat_messages(sender)
                    except Exception as exc:
                        logger.warning("Reprocess failed for %s: %s", job_id, exc)

        lower = clean_text.lower()
        if any(word in lower for word in ("showroom", "studio")):
            await self.db.set_user_mode(sender, RepairMode.SHOWROOM)
            await self._reply_text(
                sender,
                f"Switched to *{MODE_LABELS[RepairMode.SHOWROOM]}*. Send your car photo whenever ready!",
                source=source,
            )
        elif any(word in lower for word in ("detail", "polish", "wax")):
            await self.db.set_user_mode(sender, RepairMode.FULL_DETAIL)
            await self._reply_text(
                sender,
                f"Switched to *{MODE_LABELS[RepairMode.FULL_DETAIL]}*. Send your car photo whenever ready!",
                source=source,
            )
        elif any(word in lower for word in ("dent", "repair", "fix")) and len(lower) < 20:
            await self.db.set_user_mode(sender, RepairMode.DENT_ONLY)
            await self._reply_text(
                sender,
                f"Switched to *{MODE_LABELS[RepairMode.DENT_ONLY]}*. Send your car photo whenever ready!",
                source=source,
            )
        else:
            current_mode = await self.db.get_user_mode(sender)
            help_text = (
                "Send me a clear photo of your car showing any dents, scratches, or bumper scuffs, "
                "and I will generate an *After Repair* preview.\n\n"
                f"Current mode: *{MODE_LABELS[current_mode]}*"
            )
            await self._reply_text(sender, help_text, source=source, buttons=MODE_BUTTONS)

        return await self.db.list_chat_messages(sender)

    async def process_whatsapp_image(self, *, sender_id: str, media_id: str, caption: str) -> None:
        """Download temporary WhatsApp media immediately and process the dent-repair job."""
        sender = sanitize_sender_id(sender_id)
        try:
            raw_bytes = await self.whatsapp.download_media(media_id)
        except Exception as exc:
            logger.error("Failed downloading WhatsApp media %s: %s", media_id, exc)
            await self._reply_text(
                sender,
                "Sorry, I could not download that photo from WhatsApp. Please send the car image again.",
                source="whatsapp",
            )
            return

        mode = await self.db.get_user_mode(sender)
        clean_caption = sanitize_caption(caption)
        if "showroom" in clean_caption.lower():
            mode = RepairMode.SHOWROOM
        elif "polish" in clean_caption.lower() or "detail" in clean_caption.lower():
            mode = RepairMode.FULL_DETAIL

        await self.process_image_bytes(
            raw_bytes=raw_bytes,
            sender_id=sender,
            mode=mode,
            caption=clean_caption,
            source="whatsapp",
        )

    async def process_image_bytes(
        self,
        *,
        raw_bytes: bytes,
        sender_id: str,
        mode: RepairMode,
        caption: str = "",
        source: str = "simulator",
        provider_override: ProviderPreference | None = None,
        record_inbound_image: bool = True,
        raw_mask_bytes: bytes | None = None,
    ) -> RepairJobResponse:
        """Validate image, persist before asset, run AI dent repair, and deliver results."""
        sender = sanitize_sender_id(sender_id)
        clean_caption = sanitize_caption(caption)
        raw_sha = compute_sha256(raw_bytes)
        job_id = uuid.uuid4().hex[:12]

        try:
            normalized_png, _, img_size = validate_and_normalize_image(
                raw_bytes,
                max_bytes=self.settings.max_image_bytes,
                max_dimension=self.settings.max_image_dimension,
                output_format="PNG",
            )
            normalized_mask: bytes | None = None
            if raw_mask_bytes:
                normalized_mask = validate_and_normalize_mask(
                    raw_mask_bytes,
                    target_size=img_size,
                    max_bytes=self.settings.max_image_bytes,
                )
        except ImageValidationError as exc:
            await self._reply_text(sender, f"Invalid car photo: {exc}", source=source)
            raise

        before_filename = f"{job_id}_before.png"
        before_file = safe_storage_path(self.settings.storage_dir / "before", before_filename)
        before_file.write_bytes(normalized_png)

        before_url = f"/media/before/{before_filename}"
        requested_pref = (provider_override or self.router.preference).value

        job = await self.db.create_job(
            job_id=job_id,
            source=source,
            sender_id=sender,
            mode=mode,
            provider_requested=requested_pref,
            caption=clean_caption,
            before_path=before_filename,
            before_url=before_url,
        )

        if record_inbound_image:
            await self.db.add_chat_message(
                sender_id=sender,
                direction="inbound",
                msg_type="image",
                text=clean_caption,
                image_url=before_url,
                job_id=job_id,
            )

        await self._reply_text(
            sender,
            f"Inspecting your vehicle photo for dents & scratches ({MODE_LABELS[mode]})...",
            source=source,
            job_id=job_id,
        )

        started = time.perf_counter()
        await self.db.update_job(job_id, status=JobStatus.REPAIRING)

        try:
            result = await self.router.repair(
                normalized_png,
                mode=mode,
                caption=clean_caption,
                raw_sha256=raw_sha,
                mask_bytes=normalized_mask,
                preference_override=provider_override,
            )
            latency_ms = int((time.perf_counter() - started) * 1000)

            after_filename = f"{job_id}_after.jpg"
            after_file = safe_storage_path(self.settings.storage_dir / "after", after_filename)
            after_file.write_bytes(result.repaired_bytes)
            after_url = f"/media/after/{after_filename}"

            await self.db.update_job(
                job_id,
                status=JobStatus.COMPLETED,
                provider_used=result.provider_name,
                after_path=after_filename,
                after_url=after_url,
                damage_report=result.damage_report,
                latency_ms=latency_ms,
            )

            summary_caption = self._format_repair_caption(result.damage_report, result.provider_name, mode)
            follow_up_buttons = [
                QuickReplyButton(
                    id=f"reprocess:{job_id}:showroom" if mode != RepairMode.SHOWROOM else f"reprocess:{job_id}:dent_only",
                    title="Try Showroom Studio" if mode != RepairMode.SHOWROOM else "Try Original Backdrop",
                ),
                QuickReplyButton(id=f"reprocess:{job_id}:full_detail", title="Full Paint Polish"),
            ]

            await self.db.add_chat_message(
                sender_id=sender,
                direction="outbound",
                msg_type="image",
                text=summary_caption,
                image_url=after_url,
                job_id=job_id,
                buttons=follow_up_buttons,
            )

            if source == "whatsapp" and self.whatsapp.settings.whatsapp_outbound_configured:
                media_id = await self.whatsapp.upload_media(
                    result.repaired_bytes,
                    after_filename,
                    result.mime_type,
                )
                await self.whatsapp.send_image_message(sender, media_id, summary_caption)
                await self.whatsapp.send_interactive_buttons(
                    sender,
                    "Want to preview this repaired car in another style or upload another photo?",
                    follow_up_buttons,
                )

        except Exception as exc:
            latency_ms = int((time.perf_counter() - started) * 1000)
            logger.exception("Repair job %s failed", job_id)
            await self.db.update_job(
                job_id,
                status=JobStatus.FAILED,
                error_message=str(exc),
                latency_ms=latency_ms,
            )
            await self._reply_text(
                sender,
                "Sorry, something went wrong while generating the dent-repair preview. Please try again with a clearer angle.",
                source=source,
                job_id=job_id,
            )

        updated = await self.db.get_job(job_id)
        assert updated is not None
        return updated
