"""Regenerate the geometry specification using the explicitly requested Astra model."""
import base64
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
MODEL = "gpt-6-astra"
IMAGES = ["folded_side.jpg", "open_side.jpg", "open_oblique.jpg"]


def main():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY in the local process environment.")
    endpoint = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    content = [{"type": "input_text", "text": (ROOT / "artisan_prompt.txt").read_text()}]
    for name in IMAGES:
        encoded = base64.b64encode((ROOT / "reference" / name).read_bytes()).decode()
        content.append({"type": "input_image",
                        "image_url": "data:image/jpeg;base64," + encoded, "detail": "high"})
    payload = {
        "model": MODEL, "reasoning": {"effort": "high"},
        "input": [{"role": "user", "content": content}], "max_output_tokens": 6500,
    }
    request = urllib.request.Request(
        endpoint + "/responses", data=json.dumps(payload).encode(),
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json",
                 "Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(request, timeout=240) as response:
            data = json.load(response)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"Model request returned HTTP {error.code}.") from None
    except urllib.error.URLError as error:
        raise SystemExit(f"Model endpoint connection failed ({type(error.reason).__name__}).") from None

    output = "".join(part.get("text", "")
                     for item in data.get("output", [])
                     for part in item.get("content", [])
                     if part.get("type") == "output_text").strip()
    fence = chr(96) * 3
    if output.startswith(fence):
        output = output[output.find("\n") + 1:output.rfind(fence)].strip()
    design = json.loads(output)
    if design["measured_m"]["axis_distance"] != .19:
        raise SystemExit("Model changed the confirmed hinge distance. Existing design preserved.")
    generated = ROOT / "generated"
    generated.mkdir(exist_ok=True)
    (generated / "astra_design_response.txt").write_text(output)
    (ROOT / "design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2))
    record = {
        "requested_model": MODEL, "returned_model": data.get("model"),
        "response_id": data.get("id"), "provider": endpoint,
        "source_images": ["reference/" + name for name in IMAGES],
        "usage": {k: v for k, v in data.get("usage", {}).items() if k != "attribution"},
        "physical_validation": "rebuild and rerun after regeneration",
        "workflow": "Astra parameter design and local deterministic export, inspired by Artisan",
    }
    (ROOT / "generation_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print("Geometry specification saved. Run build_asset.py and repeat physics checks.")


if __name__ == "__main__":
    main()
