"""Example figures for single recordings: ICA components, scalp topographies, connectivity.

They are review and report figures, not group summaries. All take objects the pipeline already produced.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.signal import welch

SHORT = {"brain": "brain", "eye blink": "eye", "muscle artifact": "muscle", "heart beat": "heart",
         "line noise": "line noise", "channel noise": "channel", "other": "other"}
C_ART, C_BRAIN, C_EOG = "#b5651d", "#1f5a99", "#7f7f7f"


def plot_ica_components(raw_ica_input: mne.io.BaseRaw, ica: mne.preprocessing.ICA, table: pd.DataFrame,
                        title: str, fname: str, edge_s: float = 2.0, dpi: int = 200) -> str:
    """All component maps with ICLabel class and probability (removed ones marked), plus time course and spectrum of
    the removed component with the highest EOG correlation and of the brain component with the largest alpha share."""
    raw = raw_ica_input
    sf = raw.info["sfreq"]
    src = ica.get_sources(raw).get_data()
    i0, i1 = int(edge_s * sf), src.shape[1] - int(edge_s * sf)
    f, P = welch(src[:, i0:i1], fs=sf, window="hann", nperseg=int(2 * sf), noverlap=int(sf))
    sel = (f >= 1) & (f < 40)
    alpha_share = P[:, (f >= 8) & (f < 13)].sum(1) / P[:, sel].sum(1)
    t = table.copy()
    t["alpha_share"] = alpha_share
    rem = t[t.excluded]
    art_k = int(rem.sort_values("max_abs_eog_corr").component.iloc[-1]) if len(rem) else None
    br = t[(t.iclabel == "brain")]
    alpha_k = int(br.sort_values("alpha_share").component.iloc[-1]) if len(br) else None
    n = ica.n_components_
    ncol = 6
    nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(7.2, 1.15 * nrow + 2.6))
    gs = GridSpec(2, 1, height_ratios=[1.15 * nrow, 2.1], hspace=0.18, figure=fig)
    top = gs[0].subgridspec(nrow, ncol, wspace=0.15, hspace=0.55)
    M = ica.get_components()
    for k in range(n):
        ax = fig.add_subplot(top[k // ncol, k % ncol])
        mne.viz.plot_topomap(M[:, k], ica.info, axes=ax, show=False, sensors=False, contours=4, cmap="RdBu_r")
        r = t.loc[t.component == k].iloc[0]
        col = C_ART if r.excluded else ("#1a1a1a" if r.iclabel == "brain" else "#6b6b6b")
        ax.set_title(f"IC{k}  {SHORT.get(r.iclabel, r.iclabel)} {r.prob:.2f}" + ("\nremoved" if r.excluded else ""),
                     fontsize=7, color=col, fontweight="bold" if r.excluded else "normal", pad=2)
        if k in (art_k, alpha_k):
            ax.add_patch(plt.Circle((0.5, 0.5), 0.56, transform=ax.transAxes, fill=False, lw=1.4,
                                    color=C_ART if k == art_k else C_BRAIN, clip_on=False))
        if k == 0:
            ax.text(-0.05, 1.62, title, transform=ax.transAxes, fontsize=9, ha="left", va="bottom")
    bot = gs[1].subgridspec(1, 2, width_ratios=[1.45, 1], wspace=0.42)
    axb, axc = fig.add_subplot(bot[0]), fig.add_subplot(bot[1])
    shown = [(k, c, n_) for k, c, n_ in [(art_k, C_ART, "removed"), (alpha_k, C_BRAIN, "brain, kept")] if k is not None]
    if shown:
        ref = shown[0][0]
        pk = i0 + int(np.argmax(np.abs(src[ref, i0:i1])))
        s0 = int(np.clip(pk - 3 * sf, i0, max(i0, i1 - 10 * sf)))
        s1 = min(s0 + int(10 * sf), src.shape[1])
        tt = np.arange(s1 - s0) / sf
        z = lambda x: (x - x.mean()) / (x.std() or 1)
        traces = []
        eog = [c for c, ty in zip(raw.ch_names, raw.get_channel_types()) if ty == "eog"]
        if eog and art_k is not None:
            E = raw.get_data(picks=eog)
            j = int(np.argmax([abs(np.corrcoef(src[art_k], E[i])[0, 1]) for i in range(len(eog))]))
            traces.append((z(E[j, s0:s1]), C_EOG, f"{eog[j]}\nchannel"))
        for k, c, lab in shown:
            traces.append((z(src[k, s0:s1]), c, f"IC{k}\n({lab})"))
        offs = [-10 * i for i in range(len(traces))]
        for (x, c, _), o in zip(traces, offs):
            axb.plot(tt, x + o, color=c, lw=0.7)
        axb.set_yticks(offs)
        axb.set_yticklabels([n_ for _, _, n_ in traces], fontsize=7)
        for tl, (_, c, _) in zip(axb.get_yticklabels(), traces):
            tl.set_color(c)
        axb.tick_params(axis="y", length=0)
        axb.spines[["left", "top", "right"]].set_visible(False)
        axb.set_xlim(0, tt[-1])
        axb.set_xlabel("Time (s)")
        axb.set_title("Component time courses (z-scored)", loc="left", fontsize=9)
        for k, c, lab in shown:
            axc.semilogy(f[sel], P[k, sel] / P[k, sel].sum(), color=c, lw=1.2, label=f"IC{k}")
        axc.axvspan(8, 13, color="0.88", lw=0, zorder=0)
        axc.set_xlim(1, 40)
        axc.set_xlabel("Frequency (Hz)")
        axc.set_ylabel("Share of 1–40 Hz power")
        axc.legend(fontsize=7, frameon=False)
        axc.spines[["top", "right"]].set_visible(False)
        axc.set_title("Component spectra", loc="left", fontsize=9)
    fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_topographies(maps: pd.DataFrame, info: mne.Info, band: str, title: str, fname: str, dpi: int = 200) -> str:
    """Relative power of one band under each representation, on one colour scale (maps from spatial.channel_maps)."""
    d = maps[maps.band == band]
    reps = list(dict.fromkeys(d.representation))
    vmin, vmax = d.rel_pct.min(), d.rel_pct.max()
    fig, axes = plt.subplots(1, len(reps), figsize=(1.8 * len(reps) + 0.8, 2.4))
    axes = np.atleast_1d(axes)
    im = None
    for ax, rep in zip(axes, reps):
        sub = d[d.representation == rep].set_index("channel")
        inf = mne.pick_info(info, [info.ch_names.index(c) for c in sub.index if c in info.ch_names])
        im, _ = mne.viz.plot_topomap(sub.loc[inf.ch_names, "rel_pct"].values, inf, axes=ax, show=False,
                                     cmap="viridis", contours=4, vlim=(vmin, vmax))
        ax.set_title(rep, fontsize=8)
    cb = fig.colorbar(im, ax=list(axes), fraction=0.03, pad=0.02)
    cb.set_label(f"{band}, % of total power", fontsize=7)
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fname


def plot_connectivity(M: pd.DataFrame, info: mne.Info, title: str, fname: str, top_frac: float = 0.02, dpi: int = 200) -> str:
    """Matrix (diverging scale centred on 0) and head plot of each channel's mean wPLI^2 with the strongest pairs."""
    from mne.channels.layout import _find_topomap_coords
    ch = list(M.index)
    inf = mne.pick_info(info, [info.ch_names.index(c) for c in ch])
    pos = _find_topomap_coords(inf, picks=list(range(len(ch))))
    order = np.argsort(-pos[:, 1])
    W = M.values
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw=dict(width_ratios=[1.1, 1]))
    lim = float(np.abs(W).max()) or 1.0
    im = a1.imshow(W[np.ix_(order, order)], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    a1.set_xticks([]); a1.set_yticks([])
    a1.set_xlabel("channels, front → back", fontsize=8); a1.set_ylabel("channels, front → back", fontsize=8)
    fig.colorbar(im, ax=a1, fraction=0.046, pad=0.03).set_label("wPLI² (debiased)", fontsize=7)
    strength = (W.sum(1) - np.diag(W)) / (len(ch) - 1)
    im2, _ = mne.viz.plot_topomap(strength, pos, axes=a2, show=False, cmap="viridis", contours=0, sensors=False)
    iu = np.triu_indices(len(ch), 1)
    thr = np.quantile(W[iu], 1 - top_frac)
    n = 0
    for i, j in zip(*iu):
        if W[i, j] >= thr:
            a2.plot(pos[[i, j], 0], pos[[i, j], 1], color="#1a1a1a", lw=0.7, alpha=0.8, zorder=5)
            n += 1
    a2.scatter(pos[:, 0], pos[:, 1], s=3, color="white", edgecolor="0.2", lw=0.3, zorder=6)
    fig.colorbar(im2, ax=a2, fraction=0.046, pad=0.03).set_label("mean wPLI² with all others", fontsize=7)
    a2.set_title(f"strongest {top_frac:.0%} of pairs ({n})", fontsize=8)
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    fig.savefig(fname, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return fname
