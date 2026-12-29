"""Measure single-GPU SM scaling and Verlet throughput from the repository root."""

import argparse
import csv
import math
from pathlib import Path
from statistics import geometric_mean, median
import subprocess

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
BLOCK_SIZES = {32, 64, 96, 128, 160, 192, 224, 256, 384, 512, *range(576, 1025, 64)}


def results(output):
    rows = []
    baselines = {}
    for line in output.splitlines():
        if line.startswith("GPU:"):
            print(line)
        if line.startswith(("[ERROR]", "[WARNING]")):
            raise SystemExit(line)
        if not line.startswith("RESULT "):
            continue
        _, tile, sms, strong_n, strong_s, weak_n, weak_s = line.split()
        for mode, n, seconds in (("strong", strong_n, strong_s), ("weak", weak_n, weak_s)):
            n, seconds = int(n), float(seconds)
            if not math.isfinite(seconds) or seconds <= 0:
                raise SystemExit("Invalid CUDA timing")
            base_sms, base_s = baselines.setdefault((tile, mode), (int(sms), seconds))
            ratio = base_s / seconds
            rows.append({
                "mode": mode,
                "block_dim": int(tile),
                "sms": int(sms),
                "particles": n,
                "seconds_per_step": seconds,
                "updates_per_second": n / seconds,
                "speedup": ratio if mode == "strong" else "",
                "efficiency": ratio * base_sms / int(sms) if mode == "strong" else ratio,
            })
    if len({r["sms"] for r in rows}) < 2:
        raise SystemExit("Need at least two distinct SM partitions for scaling.")
    return rows


def plot(rows, path):
    strong, weak = rows[::2], rows[1::2]
    sms = [r["sms"] for r in strong]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    a.set(title=f"Strong scaling · {strong[0]['particles']:,} particles", ylabel="Speedup")
    a.plot(sms, [s / sms[0] for s in sms], "--", color="gray", label="Ideal")
    a.plot(sms, [r["speedup"] for r in strong], "o-", label="Measured")
    a.legend()
    b.set(title="Weak scaling · fixed N² per SM", ylabel="Efficiency")
    b.axhline(1, linestyle="--", color="gray")
    b.plot(sms, [r["efficiency"] for r in weak], "o-", color="teal")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    c.set(title="Verlet throughput", ylabel="Particle updates per second")
    for group, label, color in [(strong, "Fixed N", "tab:blue"), (weak, "Growing N", "teal")]:
        c.plot(sms, [r["updates_per_second"] for r in group], "o-", label=label, color=color)
    c.legend()
    for ax in (a, b, c):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sms, labels=sms)
        ax.minorticks_off()
        ax.set_xlabel("GPU streaming multiprocessors")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def compare_scaling(output):
    rows = results(output)
    for mode in ("strong", "weak"):
        for sms in sorted({r["sms"] for r in rows}):
            group = [r for r in rows if r["mode"] == mode and r["sms"] == sms]
            if {r["block_dim"] for r in group} != {32, 64, 96, 160, 512}:
                raise SystemExit("Incomplete scaling comparison")
            best = min(group, key=lambda r: r["seconds_per_step"])
            for row in group:
                row["best_block_dim"] = best["block_dim"]
            print(f"{mode:6}  {sms:3} SMs   N={best['particles']:6}   "
                  f"best {best['block_dim']:3}   {best['updates_per_second']:,.0f} updates/s")
    return rows


def plot_comparison(rows, path):
    sms = sorted({r["sms"] for r in rows})
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    a.set(title=f"Strong scaling · {rows[0]['particles']:,} particles", ylabel="Speedup")
    b.set(title="Weak scaling · fixed N² per SM", ylabel="Efficiency")
    c.set(title="Fixed particle count", ylabel="Particle updates per second")
    d.set(title="Growing particle count", ylabel="Particle updates per second")
    for tile, color, marker in [(32, "#127c72", "o"), (64, "#834fa4", "^"),
                                (96, "#d28b18", "v"), (160, "#285bc4", "s"),
                                (512, "#c64d43", "D")]:
        group = [r for r in rows if r["block_dim"] == tile]
        strong, weak = group[::2], group[1::2]
        for ax, series, key in [(a, strong, "speedup"), (b, weak, "efficiency"),
                                (c, strong, "updates_per_second"), (d, weak, "updates_per_second")]:
            ax.plot(sms, [r[key] for r in series], marker=marker, markersize=5,
                    color=color, label=str(tile))
    a.plot(sms, [s / sms[0] for s in sms], "--", color="gray", label="Ideal")
    b.axhline(1, linestyle="--", color="gray")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    for ax in (a, b, c, d):
        ax.set_xscale("log", base=2)
        ax.set_xticks(sms, labels=sms)
        ax.minorticks_off()
        ax.set_xlabel("Streaming multiprocessors")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    fig.legend(*a.get_legend_handles_labels(), loc="outside upper center", ncol=6,
               title="Threads per block", frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def block_results(output, n):
    samples = {}
    for line in output.splitlines():
        if line.startswith("GPU:"):
            print(line)
        if line.startswith(("[ERROR]", "[WARNING]")):
            raise SystemExit(line)
        if line.startswith("BLOCK "):
            _, size, value = line.split()
            seconds = float(value)
            if not math.isfinite(seconds) or seconds <= 0:
                raise SystemExit("Invalid CUDA timing")
            samples.setdefault(int(size), []).append(seconds)
    if samples.keys() != BLOCK_SIZES or any(len(pair) != 2 for pair in samples.values()):
        raise SystemExit("Incomplete block sweep")
    baseline = median(samples[512])
    rows = []
    for size, pair in sorted(samples.items()):
        seconds = median(pair)
        rows.append({
            "block_dim": size, "particles": n, "blocks": math.ceil(n / size),
            "forward_s": pair[0], "reverse_s": pair[1], "seconds_per_step": seconds,
            "updates_per_second": n / seconds, "speedup_vs_512": baseline / seconds,
        })
    return rows


def plot_blocks(rows, path):
    best = min(rows, key=lambda r: r["seconds_per_step"])
    labels = [str(r["block_dim"]) for r in rows]
    colors = ["teal" if r is best else "#3967a3" for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(18, 4.5), layout="constrained")
    fig.suptitle(f"Verlet block size sweep · {best['particles']:,} particles · full GPU")
    for ax, title, metric in [
        (axes[0], "Time per step (ms)", lambda s: s * 1000),
        (axes[1], "Thousands of particle updates per second", lambda s: best["particles"] / s / 1000),
    ]:
        values = [metric(r["seconds_per_step"]) for r in rows]
        pairs = [(metric(r["forward_s"]), metric(r["reverse_s"])) for r in rows]
        errors = [[v - min(pair) for v, pair in zip(values, pairs)],
                  [max(pair) - v for v, pair in zip(values, pairs)]]
        bars = ax.bar(labels, values, color=colors, yerr=errors, capsize=3)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set(title=title, xlabel="Threads per block")
        ax.margins(y=0.15)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    print(f"Fastest BLOCK_DIM = {best['block_dim']} · {best['updates_per_second']:,.0f} updates/s "
          f"· {best['speedup_vs_512']:.2f}x vs 512")


def range_results(output):
    timings = {}
    for line in output.splitlines():
        if line.startswith("GPU:"):
            print(line)
        if line.startswith(("[ERROR]", "[WARNING]")):
            raise SystemExit(line)
        if line.startswith("RANGE "):
            _, n, tile, repeats, seconds = line.split()
            seconds = float(seconds)
            if not math.isfinite(seconds) or seconds <= 0:
                raise SystemExit("Invalid CUDA timing")
            timings.setdefault(int(n), {})[int(tile)] = (seconds, int(repeats))
    if not timings or any(group.keys() != BLOCK_SIZES for group in timings.values()):
        raise SystemExit("Incomplete range sweep")
    rows = []
    for n, group in sorted(timings.items()):
        winner = min(group, key=lambda tile: group[tile][0])
        for tile, (seconds, repeats) in sorted(group.items()):
            rows.append({
                "particles": n, "block_dim": tile, "batches": repeats,
                "seconds_per_step": seconds, "updates_per_second": n / seconds,
                "speedup_vs_512": group[512][0] / seconds,
                "fraction_of_best": group[winner][0] / seconds, "best_block_dim": winner,
            })
        print(f"{n:>7,} particles   BLOCK_DIM {winner:3d}   {group[512][0]/group[winner][0]:.2f}x vs 512")
    # Weight particle counts equally, independent of how long each step takes.
    scores = {
        tile: geometric_mean(r["fraction_of_best"] for r in rows if r["block_dim"] == tile)
        for tile in timings[min(timings)]
    }
    best = max(scores, key=scores.get)
    print(f"Best fixed BLOCK_DIM = {best} ({scores[best]:.1%} of per-count optimum, geometric mean)")
    return rows


def plot_range(rows, path):
    groups = {}
    for row in rows:
        groups.setdefault(row["particles"], []).append(row)
    tiles = [r["block_dim"] for r in next(iter(groups.values()))]
    scores = [[100 * r["fraction_of_best"] for r in g] for g in groups.values()]
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 9), width_ratios=[5, 1],
                               layout="constrained")
    fig.suptitle("Full GPU · Verlet throughput by particle count and block size", fontsize=15)
    a.imshow(scores, cmap="viridis", vmin=0, vmax=100, aspect="auto")
    a.set_xticks(range(len(tiles)), labels=tiles)
    a.axvline(tiles.index(512) + 0.5, color="white", lw=2)
    a.set_yticks(range(len(groups)), labels=[f"{n:,}" for n in groups])
    a.set_ylabel("Particles")
    a.xaxis.tick_top()
    a.set_title("Threads per block   ·   % of fastest throughput in each row", pad=12)
    b.set_title("Fastest block size", pad=12)
    b.set_ylim(a.get_ylim())
    b.set_xlim(0, max(120, max(g[0]["best_block_dim"] for g in groups.values()) * 1.3))
    b.axis("off")
    for i, group in enumerate(groups.values()):
        for j, r in enumerate(group):
            best = r["block_dim"] == r["best_block_dim"]
            a.text(j, i, "★" if best else f"{scores[i][j]:.1f}", ha="center",
                   va="center", color="black" if scores[i][j] > 56 else "white",
                   fontsize=13 if best else 9)
        winner = group[0]["best_block_dim"]
        b.barh(i, winner, color="#18776f", height=0.65)
        b.text(winner + b.get_xlim()[1] * 0.02, i, str(winner), va="center", fontweight="bold")
    a.set_xlabel("★ Fastest measured    ·    Median of 3 batches through 10,000 particles, then 1 batch")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_large_blocks(rows, path):
    groups = {}
    for row in rows:
        groups.setdefault(row["particles"], []).append(row)
    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    ax.set_title("Do larger blocks improve Verlet throughput?", fontsize=15, pad=16)
    ax.axvline(100, color="#263238", linestyle="--", linewidth=1)
    labels = []
    for i, (n, group) in enumerate(groups.items()):
        small = max((r for r in group if r["block_dim"] <= 512), key=lambda r: r["updates_per_second"])
        large = max((r for r in group if r["block_dim"] > 512), key=lambda r: r["updates_per_second"])
        pct = 100 * large["updates_per_second"] / small["updates_per_second"]
        ax.barh(i, pct, height=0.68, color="#18776f" if pct > 100 else "#3967a3")
        ax.text(pct + 1, i, f"{pct:.1f}%", va="center", fontsize=9)
        labels.append(f"{n:>7,}     {small['block_dim']:>3}   {large['block_dim']:>4}")
    ax.set_yticks(range(len(labels)), labels=labels, fontfamily="monospace", fontsize=9)
    ax.text(-0.012, 1.01, "Particles   ≤512   >512", transform=ax.transAxes,
            ha="right", fontsize=9, fontfamily="monospace", fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, max(112, ax.get_xlim()[1] + 8))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    ax.set_xlabel("Fastest throughput at 576–1,024 threads as a percentage of the best at 32–512 threads")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare-scaling", action="store_true", help="compare scaling at 32, 64, 96, 160 and 512 threads")
    modes.add_argument("--block-range", action="store_true", help="compare tiles from 100 to 100,000 particles")
    modes.add_argument("--blocks", action="store_true", help="sweep block sizes on the full GPU")
    parser.add_argument("--particles", type=int, help="particle count (8192), or range upper limit (100000)")
    parser.add_argument("--steps", type=int, default=1, help="steps per timed batch")
    parser.add_argument("--timeout", type=int, help="sweep limit in seconds (25, 60 for --compare-scaling, 45 for --blocks, 360 for --block-range)")
    parser.add_argument("--output", type=Path, default=ROOT / "output/benchmark")
    args = parser.parse_args()
    if args.particles is None:
        args.particles = 100000 if args.block_range else 8192
    if args.timeout is None:
        args.timeout = 60 if args.compare_scaling else 25
        if args.blocks or args.block_range:
            args.timeout = 360 if args.block_range else 45
    if args.particles < 100 or args.steps < 1 or args.timeout < 1:
        parser.error("Use at least 100 particles, one step and one second.")
    try:
        subprocess.run(["make", "bin/scaling"], cwd=ROOT, check=True)
        command = [ROOT / "bin/scaling", str(args.particles), str(args.steps)]
        if args.compare_scaling:
            command.append("--compare-scaling")
        if args.blocks:
            command.append("--blocks")
        if args.block_range:
            command.append("--block-range")
        run = subprocess.run(command,
                             cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True,
                             timeout=args.timeout)
    except subprocess.TimeoutExpired:
        parser.error("GPU sweep timed out. Reduce --particles or --steps.")
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode) from e
    if args.compare_scaling:
        name, rows, plotter = "scaling_comparison", compare_scaling(run.stdout), plot_comparison
    elif args.block_range:
        name, rows, plotter = "block_range", range_results(run.stdout), plot_range
    elif args.blocks:
        name, rows, plotter = "blocks", block_results(run.stdout, args.particles), plot_blocks
    else:
        name, rows, plotter = "scaling", results(run.stdout), plot
        print(f"Full GPU: {rows[-1]['updates_per_second']:,.0f} particle updates/s")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    plotter(rows, args.output / f"{name}.png")
    if args.block_range:
        plot_large_blocks(rows, args.output / "large_blocks.png")
        print(f"Saved large_blocks.png in {args.output}")
    print(f"Saved {name}.csv and {name}.png in {args.output}")


if __name__ == "__main__":
    main()
