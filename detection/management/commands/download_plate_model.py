"""
Management command: download the keremberke YOLOv8 license-plate detection model
from HuggingFace Hub and save it where the TrafficDetector can find it.

Usage:
    python manage.py download_plate_model
"""
from django.core.management.base import BaseCommand
from django.conf import settings
from pathlib import Path


class Command(BaseCommand):
    help = "Download keremberke/yolov8n-license-plate-detection from HuggingFace"

    def handle(self, *args, **options):
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            self.stderr.write("huggingface_hub is not installed. Run: pip install huggingface_hub")
            return

        dest_dir = Path(getattr(settings, "ML_MODELS_DIR", Path(settings.BASE_DIR)))
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / "license_plate_detector.pt"

        if dest_path.exists():
            self.stdout.write(f"Model already exists at {dest_path}. Delete it first to re-download.")
            return

        import urllib.request
        import ssl

        # HuggingFace Hub sources
        hf_sources = [
            ("keremberke/yolov8n-license-plate-detection", "best.pt"),
            ("nickmuchi/yolov5-base-plates-detection", "best.pt"),
        ]

        for repo_id, filename in hf_sources:
            self.stdout.write(f"Trying HuggingFace {repo_id} …")
            try:
                downloaded = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    local_dir=str(dest_dir),
                )
                src = Path(downloaded)
                src.rename(dest_path)
                self.stdout.write(self.style.SUCCESS(f"Saved plate model to {dest_path}"))
                self.stdout.write("Restart the server for the new model to be loaded.")
                return
            except Exception as exc:
                self.stderr.write(f"  {repo_id} failed: {exc}")

        # Fallback: direct GitHub release download (no auth required)
        github_urls = [
            "https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8/raw/main/license_plate_detector.pt",
        ]
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE

        for url in github_urls:
            self.stdout.write(f"Trying direct download: {url} …")
            try:
                tmp = dest_path.with_suffix(".tmp")
                urllib.request.urlretrieve(url, str(tmp))
                tmp.rename(dest_path)
                self.stdout.write(self.style.SUCCESS(f"Saved plate model to {dest_path}"))
                self.stdout.write("Restart the server for the new model to be loaded.")
                return
            except Exception as exc:
                self.stderr.write(f"  Download failed: {exc}")

        self.stderr.write(
            "\nAll automatic downloads failed (possible network restriction).\n"
            "Manual option:\n"
            "  1. Download a YOLOv8 license plate .pt model from:\n"
            "     https://universe.roboflow.com/license-plate-recognition-rxg4e\n"
            "  2. Or use the GitHub model:\n"
            "     https://github.com/Muhammad-Zeerak-Khan/Automatic-License-Plate-Recognition-using-YOLOv8\n"
            f"  3. Save the .pt file to: {dest_path}\n"
            "  4. Restart the server."
        )
