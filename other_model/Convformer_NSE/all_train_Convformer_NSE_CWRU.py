"""Run Convformer_NSE on the CWRU experiment suite."""
import sys

if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main(["--dataset", "cwru", *sys.argv[1:]])
