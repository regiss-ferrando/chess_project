import argparse
import json

import torch

from chessfm.kickoff import evaluate, load_reference, train_reference


def main():
    parser = argparse.ArgumentParser(description='Evaluate the supplied model or train a new CPU reference.')
    parser.add_argument('--train-out', metavar='PATH', help='train and write a checkpoint here')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = train_reference(args.train_out) if args.train_out else load_reference()
    print(json.dumps(evaluate(model), indent=2))


if __name__ == '__main__':
    main()
