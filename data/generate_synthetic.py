import numpy as np
import pandas as pd
import argparse

def generate(n=5000, freq=1.0, seed=0, chaotic=False):
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    trend = 0.0005 * t  # small linear trend
    seasonal = 0.7 * np.sin(2 * np.pi * t / 50.0)  # seasonal component
    noise = 0.2 * rng.randn(n)
    if chaotic:
        # logistic map-ish component to add nonlinearity / chaos
        x = 0.5
        chaos = []
        for _ in t:
            x = 3.8 * x * (1 - x)
            chaos.append(x - 0.5)
        chaos = np.array(chaos) * 0.5
    else:
        chaos = 0.0
    series = trend + seasonal + noise + chaos
    return series

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='data/synth.csv')
    parser.add_argument('--n-samples', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--chaotic', action='store_true')
    args = parser.parse_args()

    s = generate(n=args.n_samples, seed=args.seed, chaotic=args.chaotic)
    df = pd.DataFrame({'y': s})
    df.to_csv(args.out, index=False)
    print('Saved', args.out)

if __name__ == '__main__':
    main()
