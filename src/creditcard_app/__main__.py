import json
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pdf2image import convert_from_path
from PIL import Image

load_dotenv()


def read_all_pages_as_images(pdf_path: Path) -> list[Image.Image]:
    images = convert_from_path(pdf_path)
    if not images:
        raise ValueError(f"No pages found in PDF: {pdf_path}")
    return images

# give prompt to the model, to extract structured data from the statement
def call_google_ai(images: list[Image.Image], client: genai.Client) -> dict:
    prompt = """Extract the statement period and transactions.

Return ONLY valid JSON in this schema:
{
  "period": "YYYY-MM",
  "rows": [
    {
      "tran_date": "YYYY-MM-DD",
      "post_date": "YYYY-MM-DD",
      "ref": "string",
      "description": "string",
      "amount": "number as string, negative for debit, positive for credit",
      "type": "purchase|payment|refund|fee|interest|adjustment"
    }
  ]
}

RULES:
- Return ONLY JSON, no markdown, no extra text.
- If a field is missing, use empty string.
- Choose the closest type: payments to balance -> payment; credits -> refund.
"""
    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=[prompt, *images],
    )

    text = response.text or "{}"
    return json.loads(text)

def main() -> None:
    pdf_path = Path("data/statement_nov.pdf")
    if not pdf_path.exists():
        raise FileNotFoundError(
            "PDF not found at data/statement_nov.pdf. "
            "Put your PDF in data/ and update the path if needed."
        )

    images = read_all_pages_as_images(pdf_path)
    client = genai.Client(api_key=os.getenv("GOOGLE_AI_API_KEY"))
    result = call_google_ai(images, client)
    period = result.get("period", "unknown") or "unknown"

    output_dir = Path("json")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"statement_{period}.json"
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved JSON to {output_path}")


if __name__ == "__main__":
    main()
