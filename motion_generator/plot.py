"""Plot one or more exported reference clips, without a simulator."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('clips', type=Path, nargs='+')
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(3, len(args.clips), squeeze=False, sharex='col',
                             figsize=(6*len(args.clips), 7), layout='constrained')
    for path, col in zip(args.clips, axes.T):
        with np.load(path, allow_pickle=False) as clip:
            t = clip['time']
            pos = clip['root_pos_w']*100
            col[0].set_title(f"{str(clip['skill']).title()}   /   target {float(clip['target_m'])*100:g} cm")
            col[0].plot(t, pos[:, 2], color='#116399', lw=2)
            if str(clip['skill']) == 'height':
                col[0].plot(t, clip['command'][:, 0]*100, '--', color='#d07130')
            else:
                col[1].axhline(float(clip['target_m'])*100, ls='--', color='#d07130')
            col[1].plot(t, clip['clearance'].min(1)*100, color='#07816d', lw=2)
            col[2].plot(t, np.linalg.norm(pos[:, :2]-pos[0, :2], axis=1), color='#735297', lw=2)
            for ax, name in zip(col, ['Base height', 'Lower wheel clearance', 'Horizontal drift']):
                ax.grid(alpha=.22)
                ax.set_ylabel(name+' (cm)')
                ax.spines[['top', 'right']].set_visible(False)
            col[2].set_xlabel('Time (s)')
    with args.out.open('xb') as stream:
        fig.savefig(stream, format='png', dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
