"""Run MDSCNet on the CWRU experiment suite."""
import sys

if __package__:
    from .train import main
else:
    from train import main


if __name__ == "__main__":
    main(["--dataset", "cwru", "--source", "1,3", "--snr", "-5", *sys.argv[1:]])
