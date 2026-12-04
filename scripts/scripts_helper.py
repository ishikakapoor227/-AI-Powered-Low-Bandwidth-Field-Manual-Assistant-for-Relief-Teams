import io
def nameplate_bytes():
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (600, 200), (230, 230, 230)); d = ImageDraw.Draw(img)
    d.text((30, 60), "HEXA POWER  HG-2500   2000 W", fill=(0, 0, 0))
    buf = io.BytesIO(); img.save(buf, "PNG"); return buf.getvalue()
