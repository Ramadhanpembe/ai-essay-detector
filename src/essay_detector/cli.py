import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .config import (ALL_MODELS, COMPETITION, COMPETITION_DIR, OUTPUT_DIR, TRAIN_DATASET,
                     TRAIN_FILE)


def cmd_download(args):
    if not shutil.which("kaggle"):
        sys.exit("The kaggle CLI isn't installed. Run `uv tool install kaggle` and set up your API token first.")

    subprocess.run(["kaggle", "datasets", "download", TRAIN_DATASET, "-p",
                    str(TRAIN_FILE.parent), "--unzip"], check=True)

    if args.competition:
        # needs the competition rules accepted on kaggle.com first
        COMPETITION_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(["kaggle", "competitions", "download", COMPETITION, "-p", str(COMPETITION_DIR)], check=True)
        for archive in COMPETITION_DIR.glob("*.zip"):
            shutil.unpack_archive(archive, COMPETITION_DIR)
            archive.unlink()

    print(f"Data is in {TRAIN_FILE.parent}")


def load(args):
    from .data import load_train

    path = Path(args.train)
    if not path.exists():
        sys.exit(f"{path} not found. Run `essay-detector download` first.")
    return load_train(path, sample=args.sample)


def cmd_evaluate(args):
    from .pipeline import evaluate

    results = evaluate(load(args), models=args.models, epochs=args.epochs,
                       glove_path=args.glove, raw_tfidf=args.raw_tfidf)
    print("\nHeld-out ROC AUC:")
    print(json.dumps(results, indent=4))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUTPUT_DIR / "evaluation.json"
    out.write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if k != "func"},
                               "results": results}, indent=4))
    print(f"Saved to {out}")


def cmd_predict(args):
    from .data import load_essays
    from .pipeline import predict

    essays = load_essays(args.essays)
    submission = predict(load(args), essays, models=args.models, epochs=args.epochs,
                         glove_path=args.glove, raw_tfidf=args.raw_tfidf)
    submission.to_csv(args.out, index=False)
    print(submission.head())
    print(f"Wrote {len(submission)} predictions to {args.out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="essay-detector",
        description="Detect AI-generated essays (Kaggle: LLM - Detect AI Generated Text).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download DAIGT v2 (and the competition files) with the kaggle CLI")
    p.add_argument("--competition", action="store_true", help="also download the competition files")
    p.set_defaults(func=cmd_download)

    for name, func, help_text in [
        ("evaluate", cmd_evaluate, "train on 80%% of the essays and report ROC AUC on the other 20%%"),
        ("predict", cmd_predict, "train on all essays and score new ones"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--train", default=str(TRAIN_FILE), help="training CSV with text and label columns")
        p.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
        p.add_argument("--sample", type=int, help="only use this many essays (quick runs)")
        p.add_argument("--epochs", type=int, help="override the epochs of every neural model")
        p.add_argument("--glove", help="GloVe .txt file for the BiLSTM (e.g. glove.42B.300d.txt)")
        p.add_argument("--raw-tfidf", action="store_true",
                       help="run the TF-IDF ensemble on uncleaned text, like the best leaderboard submission")
        p.set_defaults(func=func)

        if name == "predict":
            p.add_argument("--essays", required=True, help="CSV with id and text columns")
            p.add_argument("--out", default="submission.csv")

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
