"""Django management command to verify Logfire configuration and emit live test spans."""

from __future__ import annotations

import uuid

from django.core.management.base import BaseCommand, CommandError

from config.logging import (
    configure_observability,
    flush_observability,
    get_observability_status,
    traced_span,
)


class Command(BaseCommand):
    help = (
        "Verify Logfire configuration, secret hygiene, and live span export "
        "across Django/DRF, outbound HTTP, and LLM layers."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--strict",
            action="store_true",
            help="Exit with an error if LOGFIRE_TOKEN is unset, remote export is disabled, or flush fails.",
        )
        parser.add_argument(
            "--timeout-ms",
            type=int,
            default=5000,
            help="Flush timeout in milliseconds (default: 5000).",
        )

    def handle(self, *args, **options) -> None:
        strict: bool = bool(options["strict"])
        timeout_ms: int = max(500, int(options["timeout_ms"]))

        configure_observability(
            instrument_django=True,
            instrument_http=True,
            instrument_llm=True,
        )
        status = get_observability_status()
        verification_id = f"verify-{uuid.uuid4().hex[:12]}"

        self.stdout.write("Logfire Observability Verification")
        self.stdout.write(f"  Service name          : {status['service_name']}")
        self.stdout.write(f"  Environment           : {status['environment']}")
        self.stdout.write(
            f"  LOGFIRE_TOKEN set     : {'yes' if status['token_present'] else 'no'}"
        )
        self.stdout.write(
            f"  Remote export enabled : {'yes' if status['remote_export_enabled'] else 'no'}"
        )
        self.stdout.write(
            f"  Django/DRF instrumented: {'yes' if status['instrumented']['django'] else 'no'}"
        )
        self.stdout.write(
            f"  HTTP layers           : {', '.join(status['instrumented']['http']) or 'none'}"
        )
        self.stdout.write(
            f"  LLM layers            : {', '.join(status['instrumented']['llm']) or 'none'}"
        )
        self.stdout.write(f"  Verification ID       : {verification_id}")

        with traced_span(
            "observability.verify_logfire",
            verification_id=verification_id,
            service_name=status["service_name"],
            environment=status["environment"],
        ):
            with traced_span(
                "drf.verify_probe",
                verification_id=verification_id,
                http_method="GET",
                http_path="/api/health/",
            ):
                pass
            with traced_span(
                "http.verify_probe",
                verification_id=verification_id,
                target="prometheus",
            ):
                pass
            with traced_span(
                "llm.verify_probe",
                verification_id=verification_id,
                llm_model="Qwen/Qwen3-1.7B",
            ):
                pass

        flushed = flush_observability(timeout_millis=timeout_ms)
        self.stdout.write(f"  Flush completed       : {'yes' if flushed else 'no'}")

        if status["remote_export_enabled"]:
            self.stdout.write(
                self.style.SUCCESS(
                    "Live verification spans emitted. Confirm arrival in Logfire with:"
                )
            )
            self.stdout.write(
                f"  service_name = '{status['service_name']}' "
                f"AND attributes->>'verification_id' = '{verification_id}'"
            )
        else:
            self.stdout.write(
                self.style.WARNING(
                    "Remote export is disabled (LOGFIRE_TOKEN not set or sending disabled). "
                    "Export your rotated LOGFIRE_TOKEN and re-run `manage.py verify_logfire --strict`."
                )
            )

        if strict and (not status["remote_export_enabled"] or not flushed):
            raise CommandError(
                "Strict Logfire verification failed: remote export is disabled or span flush failed."
            )
