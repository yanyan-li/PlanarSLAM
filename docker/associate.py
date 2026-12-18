"""Associate TUM RGB-D rgb.txt and depth.txt by nearest timestamp (same rule as the TUM associate.py)."""
import argparse


def read_list(path):
    entries = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            entries[float(parts[0])] = parts[1]
    return entries


def associate(first, second, offset=0.0, max_difference=0.02):
    candidates = sorted(
        (abs(a - (b + offset)), a, b) for a in first for b in second
        if abs(a - (b + offset)) < max_difference)
    used_a, used_b, matches = set(), set(), []
    for _, a, b in candidates:
        if a in used_a or b in used_b:
            continue
        used_a.add(a)
        used_b.add(b)
        matches.append((a, b))
    return sorted(matches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rgb')
    parser.add_argument('depth')
    parser.add_argument('--max_frames', type=int, default=0)
    args = parser.parse_args()
    rgb, depth = read_list(args.rgb), read_list(args.depth)
    matches = associate(rgb, depth)
    if args.max_frames > 0:
        matches = matches[:args.max_frames]
    for a, b in matches:
        print('%f %s %f %s' % (a, rgb[a], b, depth[b]))


if __name__ == '__main__':
    main()
