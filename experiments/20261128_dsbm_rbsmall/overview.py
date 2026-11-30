"""Overview table of route-1' groups at their verdict iteration (the last iteration of the aligned group): anchor MIS at
renoise 50 / 10 / 5 and posterior 50 steps for every run of each group.

Usage: python experiments/20261128_dsbm_rbsmall/overview.py
"""
import json
import os

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'runs', 'experiments', '20261128_dsbm_rbsmall')
GROUPS = [('KaMIS 多解（D1）', 'd1', ['dsbm_w0.35', 'frozen_w0.35', 'frozen_w0', 'dsbm_w0']),
          ('KaMIS 多解，IPF 初始化（D2）', 'd2', ['dsbm_w0.35_ipf']), ('KaMIS 多解，不解码（D2）', 'd2', ['dsbm_w0.35_raw']),
          ('KaMIS 多解，ω = 0.5（D3）', 'd3', ['dsbm_w0.5', 'frozen_w0.5']), ('KaMIS 多解，ω = 1.0（D3）', 'd3', ['dsbm_w1.0', 'frozen_w1.0'])] + \
         [(f'{n}（D4）', f'd4_{n}', ['dsbm_w0.35', 'frozen_w0.35', 'frozen_w0'])
          for n in ('single', 'k128', 'plateau256', 'mcmcT1', 'mcmcT0.5', 'mcmcT0.25', 'k128diffuco')]
TAGS = ['anchor_renoise_t50_seed0', 'anchor_renoise_t10_seed0', 'anchor_renoise_t5_seed0', 'anchor_posterior_t50_seed0']


def main():
    print('| 终点 / 设置 | run | 判定轮 | 50 步 | 10 步 | 5 步 | 后验 50 步 |')
    print('|---|---|---|---|---|---|---|')
    for title, prefix, runs in GROUPS:
        for r in runs:
            d = os.path.join(R, f'20261128_dsbm_rbsmall_{prefix}_{r}')
            if not os.path.exists(os.path.join(d, 'state.json')):
                continue
            st = json.load(open(os.path.join(d, 'state.json')))
            k = st.get('stopped_at')
            f = os.path.join(d, f'fwd_it{k - 1}', 'eval_done.json') if k else None
            if not f or not os.path.exists(f):
                print(f'| {title} | {r} | 进行中 | | | | |'); continue
            e = json.load(open(f))
            print(f'| {title} | {r} | {k} | ' + ' | '.join(f'{e.get(t, float("nan")):.3f}' for t in TAGS) + ' |')


if __name__ == '__main__':
    main()
