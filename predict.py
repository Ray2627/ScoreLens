"""Score one image under a chosen domain using a local checkpoint."""

import argparse
from scorelens import DEFAULT_CHECKPOINT, Scorer
from scorelens.model import DOMAINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT, help='Local checkpoint directory (default: %(default)s)')
    parser.add_argument('--image', required=True)
    parser.add_argument('--domain', required=True, choices=DOMAINS)
    parser.add_argument('--device', help='Defaults to CUDA if available, otherwise CPU')
    args = parser.parse_args()
    scorer = Scorer(args.checkpoint, args.device)
    print(f'{scorer.score(args.image, args.domain):.6f}')


if __name__ == '__main__':
    main()
