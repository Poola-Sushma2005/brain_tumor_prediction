# test.py
import pdfkit
import io

html_content = "<h1>Test PDF</h1><p>This is a test.</p>"
pdf_buffer = io.BytesIO()
pdf_bytes = pdfkit.from_string(html_content, output_path=False, options={'encoding': 'UTF-8'})
pdf_buffer.write(pdf_bytes)
with open("test.pdf", "wb") as f:
    f.write(pdf_buffer.getvalue())
print("PDF generated successfully!")