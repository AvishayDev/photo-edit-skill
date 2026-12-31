"""Shared helper for photo-EDIT pipelines (the creation pipelines use ``Pipeline`` directly).

Works like a retoucher in Photoshop: the downloaded photo is opened as a locked "Original" layer, a working
copy is duplicated, and every change is a separate layer - painted pixel layers, adjustment layers and real
layer masks (loaded from a grayscale matte, like "load channel as selection -> add mask").
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

from image_studio.editor import Editor
from image_studio.paint import canvas
from image_studio.pipeline import Pipeline
from image_studio.workflows.planning import make_plan

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "projects" / "_inputs"


def download(url: str, name: str) -> Path:
    """Download a licensed source photo once (kept out of git under projects/_inputs)."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    path = INPUTS / name
    if not path.exists():
        r = requests.get(url, timeout=60, headers={"User-Agent": "agent-image-studio/0.1"})
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


class PhotoEdit:
    def __init__(self, request: str, plan: list[str], photo: Path, *, name: str, credit: dict[str, str], seed: int = 0):
        self.plan, warnings = make_plan(request, plan)
        for w in warnings:
            print("plan warning:", w)
        print(self.plan.as_markdown())
        self.ed = Editor()
        res = self.ed.open_document(str(photo), name=name)
        self.doc = res["document_id"]
        self.proj = self.ed.project(self.doc)
        (self.proj.root / "plans").mkdir(exist_ok=True)
        (self.proj.root / "plans" / f"{self.plan.id}.json").write_text(
            json.dumps(self.plan.model_dump(), indent=1, ensure_ascii=False), encoding="utf-8")
        layers = self.ed.list_layers(self.doc)["layers"]
        self.original = next(lyr["id"] for lyr in layers if lyr["name"] == "Original")
        self.p = Pipeline.attach(self.doc, self.ed, seed=seed, verbose=True)
        self.p.current_step = None
        self.W, self.H = self.p.width, self.p.height
        self.credit = credit
        self.notes: list[str] = []
        self.previews: list[str] = []
        self.t0 = time.time()
        self.photo = self.load_original()

    # ----- helpers -------------------------------------------------------------------------------
    def step(self, n: int, note: str | None = None) -> None:
        print(f"\n[step {n}/{len(self.plan.steps)}] {self.plan.steps[n - 1].text}" + (f"  -- {note}" if note else ""))
        self.p.current_step = n

    def load_original(self) -> np.ndarray:
        lyr = self.proj.doc.layer(self.original)
        return canvas.from_u8(self.ed.pixels(self.proj, lyr))

    def id(self, name: str) -> str:
        return self.p.layers[name]

    def duplicate_original(self, name: str) -> str:
        lid = self.ed.duplicate_layer(self.doc, self.original, name=name)["layer_id"]
        self.ed.set_layer_properties(self.doc, lid, locked_pixels=False)
        self.p.layers[name] = lid
        return lid

    def mask_from_array(self, layer_name: str, mask: np.ndarray) -> None:
        """Add a real layer mask from a float 0..1 matte (via a temporary grayscale channel layer)."""
        m = np.clip(mask, 0, 1).astype(np.float32)
        matte = canvas.layer(np.repeat(m[..., None], 3, axis=2), 1.0)
        tmp = self.ed.add_pixel_layer(self.doc, canvas.to_u8(matte), f"_matte for {layer_name}")["layer_id"]
        self.ed.create_layer_mask(self.doc, self.id(layer_name), source="layer_luminance", source_layer_id=tmp,
                                  replace=True)
        self.ed.delete_layer(self.doc, tmp)

    def adjust(self, name: str, adjustment: str, params: dict[str, Any], *, mask: np.ndarray | None = None,
               on: str | None = None, opacity: float = 1.0) -> str:
        lid = self.p.adjust(name, adjustment, params, on=on)
        if opacity < 1:
            self.ed.set_layer_opacity(self.doc, lid, opacity)
        if mask is not None:
            self.mask_from_array(name, mask)
        return lid

    def add(self, name: str, rgba: np.ndarray, **kw) -> str:
        return self.p.add(name, rgba, **kw)

    def composite(self) -> np.ndarray:
        return self.ed.render_doc(self.proj)

    def preview(self, tag: str, max_size: int = 1400) -> str:
        path = self.p.preview(tag, max_size=max_size)
        self.previews.append(path)
        return path

    def note(self, text: str) -> None:
        self.notes.append(text)

    def finish(self) -> dict[str, Any]:
        exports = [self.ed.export_image(self.doc, format=f)["export_path"] for f in ("png", "jpeg")]
        layered = self.ed.save_document(self.doc, format="ora").get("native_file")
        final = self.preview("final")
        report = {"request": self.plan.request, "project_path": str(self.proj.root), "exports": exports,
                  "layered_file": layered, "final_preview": final, "previews": self.previews,
                  "plan": [s.text for s in self.plan.steps], "notes": self.notes, "source_photo": self.credit,
                  "layers": [{"name": lyr["name"], "kind": lyr.get("kind"), "blend": lyr.get("blend_mode"),
                              "opacity": lyr.get("opacity")} for lyr in self.ed.list_layers(self.doc)["layers"]],
                  "seconds": round(time.time() - self.t0, 1)}
        (self.proj.root / "pipeline.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({k: report[k] for k in ("exports", "layered_file", "final_preview")}, indent=1))
        return report
