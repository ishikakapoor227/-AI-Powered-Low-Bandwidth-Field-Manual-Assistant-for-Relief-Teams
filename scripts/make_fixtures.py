"""Creates demo photos in samples/ : a readable nameplate (HG-2500) and a nameplate NOT in the manuals.
The PNGs also carry a hidden MOCKIMG tag so they work in offline mock mode; real vision models just read the drawn text."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples"; OUT.mkdir(exist_ok=True)

def plate(name, lines, mock):
    img = Image.new("RGB", (900, 520), (205, 210, 215)); d = ImageDraw.Draw(img)
    d.rectangle([30, 30, 870, 490], outline=(30, 30, 30), width=6)
    try: font = ImageFont.load_default(size=40)
    except TypeError: font = ImageFont.load_default()
    for i, line in enumerate(lines): d.text((70, 70 + i * 62), line, fill=(20, 20, 20), font=font)
    info = PngImagePlugin.PngInfo(); info.add_text("mock", "MOCKIMG:" + json.dumps(mock))
    img.save(OUT / name, pnginfo=info); print("wrote", OUT / name)

plate("nameplate_hg2500.png", ["HEXA POWER  HG-2500", "Rated output: 2000 W", "Max output: 2500 W", "Fuel: unleaded petrol", "WARNING: Use outdoors only"],
      {"equipment_type": "generator", "make": "Hexa Power", "model": "HG-2500", "visible_warnings": ["Use outdoors only"], "wet": "false"})
plate("nameplate_unknown_nx9000.png", ["NEXO PUMPS  NX-9000", "Voltage: 230 V", "Power: 1.5 kW", "Made in 2024"],
      {"equipment_type": "pump", "make": "Nexo Pumps", "model": "NX-9000", "visible_warnings": [], "wet": "unknown"})
