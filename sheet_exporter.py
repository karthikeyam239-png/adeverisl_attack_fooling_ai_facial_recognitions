from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas


def export_printable_a4_pdf(patch_png_path: str, pdf_output_path: str, template_type: str = "eyeglass_frame") -> str:
    """
    Exports an exact-millimeter 300 DPI A4 printable sticker sheet with calibration rulers.
    """
    c = canvas.Canvas(pdf_output_path, pagesize=A4)
    page_w, page_h = A4

    c.setFont("Helvetica-Bold", 15)
    c.drawString(20 * mm, page_h - 20 * mm, "Adversarial Privacy Wearable Pattern Sheet (300 DPI)")

    c.setFont("Helvetica", 10)
    c.drawString(20 * mm, page_h - 27 * mm, "PRINTING INSTRUCTIONS: Print at 100% Actual Size (Disable 'Fit to Page') on A4 Matte Sticker Paper.")
    c.drawString(20 * mm, page_h - 33 * mm, f"Selected Wearable Geometry: {template_type.upper()}")

    # Draw 100mm verification ruler
    ruler_y = page_h - 46 * mm
    c.setLineWidth(1.2)
    c.line(20 * mm, ruler_y, 120 * mm, ruler_y)
    for i in range(0, 101, 10):
        tick_x = (20 + i) * mm
        tick_h = 4 * mm if i % 50 == 0 else 2.5 * mm
        c.line(tick_x, ruler_y, tick_x, ruler_y + tick_h)
    c.setFont("Helvetica", 8)
    c.drawString(20 * mm, ruler_y - 4 * mm, "0 mm")
    c.drawString(66 * mm, ruler_y - 4 * mm, "50 mm")
    c.drawString(113 * mm, ruler_y - 4 * mm, "100 mm (Verify with physical ruler)")

    # Composite patch onto white background for clean printing
    rgba = Image.open(patch_png_path).convert("RGBA")
    white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
    flat_rgb = Image.alpha_composite(white_bg, rgba).convert("RGB")
    temp_flat = patch_png_path.replace(".png", "_flat_print.png")
    flat_rgb.save(temp_flat, dpi=(300, 300))

    # Place 3 physical sizes on the A4 sheet (Standard Adult, Medium, Compact)
    sizes_mm = [
        ("Size 1: Standard Adult Frame / Hat (140 mm wide)", 140 * mm, 140 * mm, page_h - 195 * mm),
        ("Size 2: Medium Frame / Badge (120 mm wide)", 120 * mm, 120 * mm, page_h - 265 * mm),
    ]

    for label, w_mm, h_mm, y_pos in sizes_mm:
        if y_pos < 15 * mm:
            continue
        c.setFont("Helvetica-Bold", 9)
        c.drawString(20 * mm, y_pos + h_mm + 2 * mm, label)
        c.drawImage(temp_flat, 20 * mm, y_pos, width=w_mm, height=h_mm, preserveAspectRatio=True)
        c.rect(20 * mm, y_pos, w_mm, h_mm, stroke=1, fill=0)

    c.showPage()
    c.save()
    return pdf_output_path
