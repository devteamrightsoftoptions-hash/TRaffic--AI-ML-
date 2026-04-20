from pathlib import Path
import shutil

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from analytics.models import PedestrianDensityLog, SignalAdjustmentLog
from challans.models import Challan, Payment
from detection.models import Junction, VideoUpload
from violations.models import (
    BlacklistEntry,
    NearMissIncident,
    UserViolationReport,
    Vehicle,
    Violation,
)


class Command(BaseCommand):
    help = (
        "Clear project traffic data for a fresh start while preserving Django users, "
        "user profiles, and admin login by default."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--include-junctions",
            action="store_true",
            help="Also delete configured junctions.",
        )
        parser.add_argument(
            "--clear-media",
            action="store_true",
            help="Also remove generated media files for uploads, evidence, previews, and reports.",
        )
        parser.add_argument(
            "--no-input",
            action="store_true",
            help="Run without the interactive confirmation prompt.",
        )

    def handle(self, *args, **options):
        include_junctions = options["include_junctions"]
        clear_media = options["clear_media"]
        no_input = options["no_input"]

        self._confirm(include_junctions, clear_media, no_input)

        deleted_counts = {}
        deletion_plan = [
            ("payments", Payment),
            ("challans", Challan),
            ("user_reports", UserViolationReport),
            ("near_miss_incidents", NearMissIncident),
            ("blacklist_entries", BlacklistEntry),
            ("violations", Violation),
            ("pedestrian_density_logs", PedestrianDensityLog),
            ("signal_adjustment_logs", SignalAdjustmentLog),
            ("video_uploads", VideoUpload),
            ("vehicles", Vehicle),
        ]

        for label, model in deletion_plan:
            deleted_counts[label], _ = model.objects.all().delete()

        if include_junctions:
            deleted_counts["junctions"], _ = Junction.objects.all().delete()

        if clear_media:
            self._clear_generated_media()

        self.stdout.write(self.style.SUCCESS("Project data reset completed."))
        for label, count in deleted_counts.items():
            self.stdout.write(f"- {label}: {count}")
        self.stdout.write("- users: preserved")
        self.stdout.write("- user_profiles: preserved")
        if not include_junctions:
            self.stdout.write("- junctions: preserved")

    def _confirm(self, include_junctions, clear_media, no_input):
        if no_input:
            return

        details = [
            "This will delete traffic project data",
            "Users and UserProfile records will be kept",
            "Admin login will be kept",
        ]
        if include_junctions:
            details.append("Junctions will also be deleted")
        else:
            details.append("Junctions will be kept")
        if clear_media:
            details.append("Generated media files will also be removed")

        self.stdout.write("\n".join(f"- {line}" for line in details))
        confirmation = input("Type RESET to continue: ").strip()
        if confirmation != "RESET":
            raise CommandError("Reset cancelled.")

    def _clear_generated_media(self):
        media_root = Path(settings.MEDIA_ROOT)
        target_dirs = [
            media_root / "videos",
            media_root / "evidence",
            media_root / "previews",
            media_root / "near_miss",
            media_root / "user_reports",
        ]
        for directory in target_dirs:
            if not directory.exists():
                continue
            for child in directory.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
                else:
                    child.unlink(missing_ok=True)
