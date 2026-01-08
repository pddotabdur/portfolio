import argparse
from dotenv import load_dotenv

load_dotenv()

from helper_funs import encode_pdf

DEFAULT_PDF_PATH = "data/metro_field_notes.pdf"


def parse_args():
    parser = argparse.ArgumentParser(description="Quick PDF embedding demo.")
    parser.add_argument(
        "--pdf",
        default=DEFAULT_PDF_PATH,
        help="Path to a PDF to embed (default: data/sample.pdf).",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    encode_pdf(args.pdf)
    print("Encoded PDF into an in-memory FAISS index.")
            


if __name__ == "__main__":
    main()
    
