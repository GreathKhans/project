from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path


class ELIPReranker:
    def __init__(
        self,
        enabled: bool = False,
        checkpoint_path: str | None = None,
        elip_root: str | None = None,
        python_exe: str | None = None,
        batch_size: int = 8,
        timeout: int = 600,
    ):
        self.enabled = enabled
        self.checkpoint_path = checkpoint_path
        self.batch_size = batch_size
        self.timeout = timeout

        project_root = Path(__file__).resolve().parents[1]

        self.elip_root = Path(elip_root) if elip_root else (
            project_root / "external" / "ELIP" / "ELIP-C"
        )

        self.python_exe = Path(python_exe) if python_exe else (
            self.elip_root / ".venv_elip" / "Scripts" / "python.exe"
        )

        self.script_path = self.elip_root / "run_elip_rerank.py"

    def is_available(self) -> bool:
        return (
            self.enabled
            and self.elip_root.exists()
            and self.python_exe.exists()
            and self.script_path.exists()
        )

    def _candidate_image_path(self, candidate: dict) -> str:
        project_root = Path(__file__).resolve().parents[1]

        for key in ["image_path", "image_url", "path", "filepath", "file"]:
            value = candidate.get(key)
            if not value:
                continue

            path = Path(str(value))

            if not path.is_absolute():
                path = project_root / path

            return str(path.resolve())

        raise ValueError(
            f"ELIP candidate has no image path. Available keys: {list(candidate.keys())}"
        )

    def rerank(self, query: str, candidates: list[dict], top_k: int = 10) -> list[dict]:
        print(
        f"[ELIP] rerank called | enabled={self.enabled} | available={self.is_available()} | candidates={len(candidates)} | top_k={top_k}",
        flush=True
)
        if not self.enabled:
            return candidates[:top_k]

        if not self.is_available():
            raise RuntimeError(
                "ELIP is enabled but external ELIP-C wrapper is not available. "
                f"elip_root={self.elip_root}, "
                f"python_exe={self.python_exe}, "
                f"script_path={self.script_path}"
            )

        if not candidates:
            return []

        payload_candidates = []
        for candidate in candidates:
            item = dict(candidate)
            item["image_path"] = self._candidate_image_path(candidate)
            payload_candidates.append(item)

        payload = {
            "query": query,
            "candidates": payload_candidates,
            "top_k": top_k,
            "batch_size": self.batch_size,
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)
            input_path = tmpdir / "elip_input.json"
            output_path = tmpdir / "elip_output.json"

            input_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            cmd = [
                str(self.python_exe),
                str(self.script_path),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
            ]

            proc = subprocess.run(
                cmd,
                cwd=str(self.elip_root),
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            if proc.returncode != 0:
                raise RuntimeError(
                    "ELIP subprocess failed.\n"
                    f"CMD: {' '.join(cmd)}\n"
                    f"STDOUT:\n{proc.stdout}\n"
                    f"STDERR:\n{proc.stderr}"
                )

            if not output_path.exists():
                raise RuntimeError("ELIP subprocess finished but output JSON was not created.")

            output = json.loads(output_path.read_text(encoding="utf-8"))

        if output.get("errors"):
            raise RuntimeError(f"ELIP scoring errors: {output['errors'][:3]}")

        results = output["results"]

        for i, item in enumerate(results, start=1):
            item["rank"] = i
            item["source"] = "elip"

        return results[:top_k]