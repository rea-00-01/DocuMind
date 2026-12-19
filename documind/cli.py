import argparse
import sys
from documind.config import settings
from documind.ingestion import inspect_pdf
from documind.pipeline import ask, build_index, load_index

def main() -> None:
    parser = argparse.ArgumentParser(description="DocuMind local PDF Q&A")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="Extract, chunk, embed, and save PDFs from PDF_DIR")
    commands.add_parser("inspect", help="Show which pages in PDF_DIR need OCR")
    search_parser = commands.add_parser(
        "search", help="Show retrieved passages without sending them to Ollama"
    )
    search_parser.add_argument("question", nargs="+", help="Question or search phrase")
    ask_parser = commands.add_parser("ask", help="Ask a question about indexed PDFs")
    ask_parser.add_argument("question", nargs="+", help="Question to ask")
    args = parser.parse_args()
    try:
        if args.command == "index":
            count = build_index()
            print(f"Indexed {count} chunks in data/index (or INDEX_DIR).")
        elif args.command == "inspect":
            files = sorted(settings.pdf_dir.glob("*.pdf"))
            if not files:
                print(f"No PDF files found in {settings.pdf_dir}")
            for pdf in files:
                print(f"\n{pdf.name}")
                print("page  chars  images  label")
                for r in inspect_pdf(pdf):
                    print(f"{r['page']:>4}  {r['chars']:>5}  "
                          f"{r['image_coverage']:>6.0%}  {r['label']}")
        elif args.command == "search":
            question = " ".join(args.question)
            index = load_index()
            hits = index.search(
                question,
                settings.top_k,
                settings.reranker_model,
                settings.rerank_candidates,
            )
            if not hits:
                print("No passages found.")
            for rank, hit in enumerate(hits, start=1):
                meta = hit["metadata"]
                print(f"\n[{rank}] {meta['source']}, p. {meta['page']} "
                      f"(reranker raw score {hit['score']:.4f}; "
                      f"dense cosine {hit['dense_score']:.4f})")
                print(hit["text"])
        else:
            result = ask(" ".join(args.question))
            print(result["answer"])
            print("\nSources:")
            for source in result["sources"]:
                print(f"- {source['source']}, p. {source['page']} (score {source['score']})")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

if __name__ == "__main__":
    main()