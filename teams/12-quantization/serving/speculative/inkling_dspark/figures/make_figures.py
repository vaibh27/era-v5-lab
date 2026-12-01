#!/usr/bin/env python3
"""The README's figures, light and dark SVG of each:  python figures/make_figures.py  (from inkling_dspark/)

step       one speculative step: the draft proposes, the target checks the tokens in one forward pass, the accepted ones stay
           (a slow highlight loops over the kept tokens; a static frame is complete without it)
speedup    speed-up against the model alone with 95% intervals: the fixed-order run against the counterbalanced rerun, and
           each round of the rerun
position   speed by position in the round and by round (each mode's mean speed = 1.00), the check on the order effect
neartie    D1: the top-2 gap at the two first differing tokens against the distribution of gaps over all positions

Every number comes from ../results/*.json (a3_counterbalanced_stats.json, a3_stats.json for the fixed-order run,
d1_dspark_divergence.json), never typed in; the numbers drawn go to figures/values.json as well. Surfaces, colours, fonts and
the motion rules come from the Team 12 house helper quant_error/figures/svgkit.py (imported as quant_error/results/
olmoe_pilot/figures/make_figures.py does); it needs fonttools and brotli (pip install fonttools==4.68.0 brotli==1.2.1), and
with these versions a rerun reproduces the SVGs byte for byte. Colours: navy = 3 drafted, brass = 7 drafted, green = the
model alone (the four series colours of svgkit.py passed palette checks on both surfaces of each theme); a mark's identity is
also carried by its shape or label, never by colour alone. Motion: only `step` moves, only under prefers-reduced-motion:
no-preference, and it is CSS inside the SVG; the other figures fade in once like the house figures. --static writes the
finished state only (for previews).
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent / 'results'
sys.path.insert(0, str(HERE.parents[3] / 'quant_error' / 'figures'))   # quant_error/figures: svgkit.py
import svgkit as kit  # noqa: E402
from svgkit import Svg, W, header  # noqa: E402

MODES = ('alone', 'dspark:default', 'dspark:7')
LABEL = {'dspark:default': 'DSpark, default draft length', 'dspark:7': 'DSpark, 7 drafted', 'alone': 'model alone'}
SERIES = {'alone': 'green', 'dspark:default': 'navy', 'dspark:7': 'brass'}
ORD = {1: '1st', 2: '2nd', 3: '3rd'}


def g2(x: float) -> str:
    return f'{x:.2g}'


def load() -> dict:
    cb = json.loads((RES / 'a3_counterbalanced_stats.json').read_text(encoding='utf-8'))
    fx = json.loads((RES / 'a3_stats.json').read_text(encoding='utf-8'))
    d1 = json.loads((RES / 'd1_dspark_divergence.json').read_text(encoding='utf-8'))
    mode = {m['mode']: m for m in cb['modes']}
    fixed = {m['mode']: m for m in fx['modes']}
    pos_of = {(l['round'], l['mode']): l['position'] for l in cb['launches']}
    return dict(cb=cb, mode=mode, fixed=fixed, fixed_order=fx['setup']['mode_order'], pos_of=pos_of, d1=d1['summary'], d1_per_prompt=d1['per_prompt'])


def mark(s: Svg, kind: str, x: float, y: float, col: str, r: float = 5.5, title: str = '') -> None:
    """kind 'fill': a filled dot with a 2px surface ring; 'hollow': a ring in the series colour."""
    p = s.p
    t = f'<title>{title}</title>' if title else ''
    if kind == 'hollow':
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r - 0.5}" fill="{p["bg"]}" stroke="{col}" stroke-width="2">{t}</circle>')
    else:
        s.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" stroke="{p["bg"]}" stroke-width="2">{t}</circle>')


# ------------------------------------------------------------------------------------------------------------- step
def step(theme, static, v, values):
    s = Svg(theme, 430, static); p = s.p
    m3, m7 = v['mode']['dspark:default'], v['mode']['dspark:7']
    n = round(m3['drafted_per_verify_step'])
    per_step = m3['mean_accepted_length_per_verify_step']
    acc = min(max(round(per_step - 1), 0), n - 1)          # the example: the mean number of accepted drafts, rounded
    assert 0 < n <= 4, 'the diagram draws up to 4 drafted tokens'
    header(s, 'SPECULATIVE DECODING · ONE STEP', 'The draft proposes, the model checks all of it at once',
           f'DSpark drafts {n} tokens; the target model reads them in one forward pass and keeps what it agrees with')
    CX, CW, X0, CHW, GAP, H = 214, 176, 408, 66, 10, 38
    xs = [X0 + k * (CHW + GAP) for k in range(n)]
    end = xs[-1] + CHW
    ky = {'draft': 140, 'check': 208, 'keep': 276}
    for i, (key, lab) in enumerate((('draft', '1 · DRAFT'), ('check', '2 · CHECK'), ('keep', '3 · KEEP'))):
        s.text(36, ky[key] + 24, lab, 'cap', wrap=f'f@{.15 + .1 * i:.2f}')

    def chip(x, y, label, col, kind):
        dash = ' stroke-dasharray="4 3"' if kind == 'dropped' else ''
        sw = 1.5 if kind != 'own' else 2
        fill = p['card']
        s.add(f'<g{s.anim("s", .3)}><rect x="{x}" y="{y}" width="{CHW}" height="{H}" rx="9" fill="{fill}" stroke="{col}" stroke-width="{sw}"{dash}/></g>')
        mx, my = x + 17, y + H / 2
        if kind == 'kept':      # tick
            s.add(f'<path d="M{mx - 5:.1f},{my:.1f} l3.6,4 l6.6,-8.4" fill="none" stroke="{col}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>')
        elif kind == 'dropped':  # cross
            s.add(f'<path d="M{mx - 4.5:.1f},{my - 4.5:.1f} l9,9 m0,-9 l-9,9" fill="none" stroke="{p["muted"]}" stroke-width="2" stroke-linecap="round"/>')
        elif kind == 'own':      # dot
            s.add(f'<circle cx="{mx:.1f}" cy="{my:.1f}" r="3.4" fill="{col}"/>')
        s.text(x + (CHW / 2 if kind == 'draft' else 42), y + H / 2 + 4.3, label, 'nb', 'middle', fill=p['muted'] if kind == 'dropped' else p['ink'])

    # row 1: the text so far and the drafted tokens
    s.add(f'<g{s.anim("s", .2)}><rect x="{CX}" y="{ky["draft"]}" width="{CW}" height="{H}" rx="9" fill="{p["soft"]}" stroke="{p["line"]}"/></g>')
    s.text(CX + CW / 2, ky['draft'] + H / 2 + 4.3, 'text so far', 'lab', 'middle', wrap='f@.25')
    for k, x in enumerate(xs):
        chip(x, ky['draft'], f'd{k + 1}', p['brass'], 'dropped' if k >= acc else 'draft')
    s.text(X0, ky['draft'] - 8, f'DSPARK PROPOSES {n}', 'cap', wrap='f@.3')
    # row 2: one forward pass of the target over the text and the drafted tokens
    s.add(f'<g{s.anim("s", .5)}><rect x="{CX}" y="{ky["check"]}" width="{end - CX}" height="{H}" rx="9" fill="{p["soft"]}" stroke="{p["navy"]}" stroke-width="1.5"/></g>')
    s.text(CX + (end - CX) / 2, ky['check'] + H / 2 + 4.3, 'target model: one forward pass over the text and all drafted tokens', 'lab2', 'middle', wrap='f@.55')
    for x in xs + [CX + CW / 2]:
        cx = x + (CHW / 2 if x != CX + CW / 2 else 0)
        s.add(f'<line x1="{cx:.1f}" y1="{ky["draft"] + H + 3}" x2="{cx:.1f}" y2="{ky["check"] - 3}" stroke="{p["link"]}" stroke-width="1.4"/>')
    # row 3: what stays
    s.add(f'<g{s.anim("s", .7)}><rect x="{CX}" y="{ky["keep"]}" width="{CW}" height="{H}" rx="9" fill="{p["soft"]}" stroke="{p["line"]}"/></g>')
    s.text(CX + CW / 2, ky['keep'] + H / 2 + 4.3, 'text so far', 'lab', 'middle', wrap='f@.75')
    for k in range(acc):
        chip(xs[k], ky['keep'], f'd{k + 1}', p['green'], 'kept')
    chip(xs[acc], ky['keep'], 't', p['navy'], 'own')
    for x in xs[:acc + 1] + [CX + CW / 2]:
        cx = x + (CHW / 2 if x != CX + CW / 2 else 0)
        y1, y2 = ky['check'] + H + 3, ky['keep'] - 5
        s.add(f'<line x1="{cx:.1f}" y1="{y1}" x2="{cx:.1f}" y2="{y2}" stroke="{p["link"]}" stroke-width="1.4"/>'
              f'<path d="M{cx - 3.5:.1f},{y2 - 5} L{cx:.1f},{y2 + 1} L{cx + 3.5:.1f},{y2 - 5}" fill="none" stroke="{p["link"]}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/>')
    # the highlight that loops over the kept tokens (invisible in the static frame)
    if not static:
        for j, (k, col) in enumerate([(k, p['green']) for k in range(acc)] + [(acc, p['navy'])]):
            s.add(f'<rect class="hl" x="{xs[k] - 4}" y="{ky["keep"] - 4}" width="{CHW + 8}" height="{H + 8}" rx="12" fill="none" '
                  f'stroke="{col}" stroke-width="2.2" opacity="0" style="animation-delay:{.4 + .9 * j:.2f}s"/>')
    # the measured number
    RX = 684
    s.text(RX, ky['keep'] - 12, 'TOKENS PER', 'cap', wrap='f@.8')
    s.text(RX, ky['keep'], 'TARGET PASS', 'cap', wrap='f@.8')
    s.text(RX, ky['keep'] + 36, f'{per_step:.2f}', 'big', wrap='f@.85')
    s.text(RX, ky['keep'] + 58, f'at {n} drafted, measured', 'lab', wrap='f@.9')
    s.text(RX, ky['keep'] + 74, f'{m7["mean_accepted_length_per_verify_step"]:.2f} at 7 drafted', 'n', fill=p['muted'], wrap='f@.9')
    s.text(36, ky['keep'] + 74, f'An example step: {acc} of {n} drafts accepted (the measured mean is {per_step - 1:.2f}).', 'lab', wrap='f@.9')
    s.text(36, ky['keep'] + 92, 'The target adds its own token at the first mismatch.', 'lab', wrap='f@.9')
    # legend
    ly = 410
    items = [('kept', p['green'], 'draft accepted'), ('own', p['navy'], "target's own token at the first mismatch"), ('dropped', p['muted'], 'draft dropped')]
    x = 36
    for kind, col, lab in items:
        if kind == 'kept':
            s.add(f'<rect x="{x}" y="{ly - 10}" width="14" height="12" rx="3" fill="{p["card"]}" stroke="{col}" stroke-width="1.5"/>')
        elif kind == 'own':
            s.add(f'<rect x="{x}" y="{ly - 10}" width="14" height="12" rx="3" fill="{p["card"]}" stroke="{col}" stroke-width="2"/>')
        else:
            s.add(f'<rect x="{x}" y="{ly - 10}" width="14" height="12" rx="3" fill="{p["card"]}" stroke="{col}" stroke-width="1.5" stroke-dasharray="3 2"/>')
        s.text(x + 22, ly, lab, 'lab')
        x += 22 + 6.4 * len(lab) + 26
    if not static:
        extra = ('@media (prefers-reduced-motion:no-preference){'
                 '@keyframes hl{0%,3%{opacity:0}12%,24%{opacity:1}36%,100%{opacity:0}}'
                 '.hl{animation:hl 5.4s ease-in-out infinite}}'
                 '@media (prefers-reduced-motion:reduce){.hl{animation:none!important;opacity:0}}')
    else:
        extra = ''
    values['step'] = dict(drafted_per_step=n, example_accepted=acc, tokens_per_step_default=per_step,
                          tokens_per_step_7=m7['mean_accepted_length_per_verify_step'], loop_s=5.4)
    out = s.render('One speculative step',
                   f'The draft proposes {n} tokens, the target model checks them in one forward pass, the accepted ones are kept and '
                   f'the target adds its own token at the first mismatch. Measured: {per_step:.2f} tokens per target pass at {n} drafted.')
    return out.replace('</style>', extra + '</style>', 1)


# --------------------------------------------------------------------------------------------------------- speedup
def speedup(theme, static, v, values):
    p = kit.PAL[theme]
    cb, mode, fixed = v['cb'], v['mode'], v['fixed']
    R = cb['setup']['rounds']
    lo = min([1.0] + [mode[m]['speedup_ci95'][0] for m in MODES[1:]] + [fixed[m]['speedup_ci95'][0] for m in MODES[1:]]
             + [x for m in MODES[1:] for x in mode[m]['speedup_by_round']])
    hi = max([mode[m]['speedup_ci95'][1] for m in MODES[1:]] + [fixed[m]['speedup_ci95'][1] for m in MODES[1:]]
             + [x for m in MODES[1:] for x in mode[m]['speedup_by_round']])
    a0, a1 = math.floor((lo - 0.03) * 20) / 20, math.ceil((hi + 0.03) * 20) / 20
    X0, X1 = 250, 690
    xs = lambda x: X0 + (x - a0) / (a1 - a0) * (X1 - X0)
    PH, RH = 30, 27                                        # panel head, row height
    rows_per_panel = 2 + R
    H = 112 + 2 * (PH + rows_per_panel * RH + 14) + 64
    s = Svg(theme, H, static)
    moved = max(abs(mode[m]['speedup'] - fixed[m]['speedup']) for m in MODES[1:])
    header(s, 'A3 · SPEED-UP AGAINST THE MODEL ALONE · 20 PROMPTS · GREEDY · 192 TOKENS',
           f'Rotating the run order moved the speed-up by at most {moved:.2f}',
           'Tokens per second against the model alone; bars are 95% intervals (counterbalanced: prompts and rounds resampled)')
    y = 112
    drawn = {}
    top = y
    for pi, md in enumerate(MODES[1:]):
        col, M, F = p[SERIES[md]], mode[md], fixed[md]
        n = round(M['drafted_per_verify_step'])
        s.text(36, y + 18, f'{n} DRAFTED TOKENS' + (' (DEFAULT)' if md == 'dspark:default' else ''), 'cap', wrap=f'f@{.15 + .2 * pi:.2f}')
        y0 = y + PH
        rows = [('fixed order, one run', 'hollow', F['speedup'], F['speedup_ci95'], f'ran {ORD[v["fixed_order"].index(md) + 1]}', None),
                ('counterbalanced, pooled', 'fill', M['speedup'], M['speedup_ci95'], '', None)]
        for r in range(R):
            rows.append((f'round {r + 1}', 'small', M['speedup_by_round'][r], None, f'ran {ORD[v["pos_of"][(r + 1, md)]]}', r))
        for k, (lab, kind, val, ci, note, r) in enumerate(rows):
            yy = y0 + k * RH + RH / 2
            d = .35 + .06 * k + .2 * pi
            s.text(36, yy + 4, lab, 'lab2' if kind != 'small' else 'lab', wrap=f'f@{d:.2f}')
            if note:
                s.text(212, yy + 4, note, 'ax', 'end', wrap=f'f@{d:.2f}')
            if ci:
                s.add(f'<line x1="{xs(ci[0]):.1f}" y1="{yy:.1f}" x2="{xs(ci[1]):.1f}" y2="{yy:.1f}" stroke="{col}" stroke-width="2" stroke-linecap="round"'
                      f'{s.anim("s", d)}/>')
            ttl = f'{lab}: {val:.2f}' + (f' [{ci[0]:.2f}, {ci[1]:.2f}]' if ci else '')
            if kind == 'hollow':
                mark(s, 'hollow', xs(val), yy, col, 5.5, ttl)
            elif kind == 'fill':
                mark(s, 'fill', xs(val), yy, col, 6, ttl)
            else:
                mark(s, 'fill', xs(val), yy, col, 4, ttl)
            txt = f'{val:.2f}' + (f' [{ci[0]:.2f}, {ci[1]:.2f}]' if ci else '')
            s.text(844, yy + 4, txt, 'nb' if kind == 'fill' else 'n', 'end', fill=p['ink'] if kind != 'small' else p['muted'], wrap=f'f@{d:.2f}')
        drawn[md] = dict(fixed=[F['speedup'], *F['speedup_ci95']], counterbalanced=[M['speedup'], *M['speedup_ci95']],
                         rounds=M['speedup_by_round'], round_positions=[v['pos_of'][(r + 1, md)] for r in range(R)],
                         fixed_position=v['fixed_order'].index(md) + 1, drafted=n)
        y = y0 + rows_per_panel * RH + 14
    bottom = y - 8
    # axis, grid, the 1.0 line
    step_ = 0.1 if (a1 - a0) > 0.5 else 0.05
    t = math.ceil(a0 / step_ - 1e-9) * step_
    while t <= a1 + 1e-9:
        s.add(f'<line x1="{xs(t):.1f}" y1="{top + PH - 6}" x2="{xs(t):.1f}" y2="{bottom}" stroke="{p["grid"]}"/>')
        s.text(xs(t), bottom + 16, f'{t:.2f}', 'ax', 'middle')
        t += step_
    s.add(f'<line x1="{xs(1):.1f}" y1="{top + PH - 6}" x2="{xs(1):.1f}" y2="{bottom}" stroke="{p["muted"]}" stroke-width="1.4" stroke-dasharray="4 3"/>')
    s.text(xs(1) + 6, top + 12, '1.00 = the model alone', 'ax')
    s.text(X1, bottom + 34, 'speed-up →', 'ax', 'end')
    # legend
    ly = H - 22
    mark(s, 'hollow', 42, ly - 4, p['muted'], 5.5)
    s.text(54, ly, 'fixed order, one run per mode (first measurement)', 'lab')
    mark(s, 'fill', 360, ly - 4, p['muted'], 6)
    s.text(372, ly, 'counterbalanced, 3 rounds pooled', 'lab')
    mark(s, 'fill', 598, ly - 4, p['muted'], 4)
    s.text(608, ly, 'one round of the rerun', 'lab')
    values['speedup'] = dict(axis=[a0, a1], panels=drawn)
    return s.render('Speed-up against the model alone, fixed order and counterbalanced',
                    '; '.join(f'{md} ({drawn[md]["drafted"]} drafted): fixed order {drawn[md]["fixed"][0]:.2f} '
                              f'[{drawn[md]["fixed"][1]:.2f}, {drawn[md]["fixed"][2]:.2f}], counterbalanced {drawn[md]["counterbalanced"][0]:.2f} '
                              f'[{drawn[md]["counterbalanced"][1]:.2f}, {drawn[md]["counterbalanced"][2]:.2f}], rounds '
                              + ', '.join(f'{x:.2f}' for x in drawn[md]['rounds']) for md in MODES[1:]))


# -------------------------------------------------------------------------------------------------------- position
def position(theme, static, v, values):
    p = kit.PAL[theme]
    cb = v['cb']
    R = cb['setup']['rounds']
    pe, re_ = cb['position_effect'], cb['round_effect']
    vals = [x for e in (pe, re_) for d in e['per_mode_normalised_speed'] for x in d.values()]
    lo, hi = min(vals + [1.0]), max(vals + [1.0])
    a0, a1 = math.floor((lo - 0.01) * 50) / 50, math.ceil((hi + 0.01) * 50) / 50
    H = 384
    s = Svg(theme, H, static)
    header(s, "A3 · THE ORDER CHECK · EACH MODE'S MEAN SPEED = 1.00",
           f'The first launch of a round ran {100 * (1 - pe["mean_normalised_speed"][0]):.1f}% slower than its mode\'s mean',
           "Each dot is one launch of 20 prompts, relative to the mean of that mode's three launches; the bar is the mean of the three")
    PY0, PY1 = 132, 262
    ys = lambda x: PY1 - (x - a0) / (a1 - a0) * (PY1 - PY0)
    panels = [('BY POSITION IN THE ROUND', pe, 'position', 36, 436), ('BY ROUND', re_, 'round', 464, 844)]
    offs = {'alone': -26, 'dspark:default': 0, 'dspark:7': 26}
    drawn = {}
    for pi, (cap, e, key, px0, px1) in enumerate(panels):
        s.text(px0, 118, cap, 'cap', wrap=f'f@{.15 + .15 * pi:.2f}')
        cw = (px1 - px0 - 38) / R
        cx = lambda k: px0 + 38 + cw * (k + .5)
        t = math.ceil(a0 * 50 - 1e-9) / 50
        while t <= a1 + 1e-9:                              # grid every 0.02 (labels every 0.04)
            s.add(f'<line x1="{px0 + 34}" y1="{ys(t):.1f}" x2="{px1}" y2="{ys(t):.1f}" stroke="{p["grid"]}"/>')
            if round(t * 50) % 2 == 0:
                s.text(px0 + 28, ys(t) + 3.5, f'{t:.2f}', 'ax', 'end')
            t += 0.02
        s.add(f'<line x1="{px0 + 34}" y1="{ys(1):.1f}" x2="{px1}" y2="{ys(1):.1f}" stroke="{p["muted"]}" stroke-width="1.4" stroke-dasharray="4 3"/>')
        for k in range(R):
            s.text(cx(k), PY1 + 22, f'{ORD[k + 1]} {key}' if key == 'position' else f'round {k + 1}', 'lab', 'middle')
            per = e['per_mode_normalised_speed'][k]
            mean = e['mean_normalised_speed'][k]
            s.add(f'<line x1="{cx(k) - 38:.1f}" y1="{ys(mean):.1f}" x2="{cx(k) + 38:.1f}" y2="{ys(mean):.1f}" stroke="{p["ink"]}" stroke-width="2" stroke-linecap="round"'
                  f'{s.anim("s", .4 + .1 * k)}/>')
            s.text(cx(k), PY1 + 40, f'mean {mean:.3f}', 'ax', 'middle')
            for md in MODES:
                mark(s, 'fill', cx(k) + offs[md], ys(per[md]), p[SERIES[md]], 5, f'{LABEL[md]}, {ORD[k + 1]} {key}: {per[md]:.3f}')
        drawn[key] = dict(mean=e['mean_normalised_speed'], ratio_3_over_1=e['ratio_3_over_1'], ci=e['ratio_3_over_1_ci95_prompts'],
                          per_mode=e['per_mode_normalised_speed'])
        s.text(px1, PY1 + 64, f'3rd / 1st: {e["ratio_3_over_1"]:.3f} [{e["ratio_3_over_1_ci95_prompts"][0]:.3f}, {e["ratio_3_over_1_ci95_prompts"][1]:.3f}]'
               if key == 'position' else f'round 3 / round 1: {e["ratio_3_over_1"]:.3f} [{e["ratio_3_over_1_ci95_prompts"][0]:.3f}, {e["ratio_3_over_1_ci95_prompts"][1]:.3f}]',
               'n', 'end', fill=p['muted'])
    ly = H - 18
    x = 36
    for md in MODES:
        mark(s, 'fill', x + 6, ly - 4, p[SERIES[md]], 5)
        s.text(x + 18, ly, LABEL[md], 'lab')
        x += 18 + 6.4 * len(LABEL[md]) + 30
    s.add(f'<line x1="{x}" y1="{ly - 4}" x2="{x + 22}" y2="{ly - 4}" stroke="{p["ink"]}" stroke-width="2" stroke-linecap="round"/>')
    s.text(x + 30, ly, 'mean of the three modes', 'lab')
    values['position'] = dict(axis=[a0, a1], panels=drawn)
    return s.render('Speed by position in the round and by round',
                    f'Mean normalised speed by position: {", ".join(f"{x:.3f}" for x in pe["mean_normalised_speed"])}; by round: '
                    f'{", ".join(f"{x:.3f}" for x in re_["mean_normalised_speed"])}. Position 3 over position 1: {pe["ratio_3_over_1"]:.3f}.')


# --------------------------------------------------------------------------------------------------------- neartie
def neartie(theme, static, v, values):
    p = kit.PAL[theme]
    d1 = v['d1']
    G = d1['alone_1_all_positions_gap_nats']
    split = d1['alone_1_vs_dspark_3']['differing']
    per = {x['id']: x for x in v['d1_per_prompt']}
    H = 434
    s = Svg(theme, H, static)
    header(s, 'D1 · THE TWO PROMPTS WHERE THE TEXT SPLIT',
           'Where the text split, the top two tokens were nearly tied',
           'Gap between the top two tokens, in nats, log scale. Track: all positions of the model alone. Dots: the gap at the first differing token')
    X0, X1, L0, L1 = 56, 824, -3.0, 1.0
    xs = lambda g: X0 + (math.log10(g) - L0) / (L1 - L0) * (X1 - X0)
    top, bot = 118, 356
    band = xs(0.1)
    s.add(f'<rect x="{X0}" y="{top}" width="{band - X0:.1f}" height="{bot - top}" rx="6" fill="{p["soft"]}"{s.anim("s", .2)}/>')
    s.text(X0 + 8, bot - 8, f'gap below 0.1 nats: {100 * G["frac_below_0p1"]:.1f}% of positions', 'lab', wrap='f@.4')
    for e in range(-3, 2):                                  # decade grid
        s.add(f'<line x1="{xs(10 ** e):.1f}" y1="{top}" x2="{xs(10 ** e):.1f}" y2="{bot}" stroke="{p["grid"]}"/>')
        s.text(xs(10 ** e), bot + 18, f'{10 ** e:g}', 'ax', 'middle')
    s.text(X1, bot + 36, 'top-2 gap, nats →', 'ax', 'end')
    # the track of all positions
    ty = 178
    s.text(36, 138, f'ALL {G["n"]:,} POSITIONS OF THE MODEL ALONE', 'cap', wrap='f@.3')
    s.add(f'<rect x="{xs(G["min"]):.1f}" y="{ty - 5}" width="{xs(G["median"]) - xs(G["min"]):.1f}" height="10" rx="5" fill="{p["card"]}" stroke="{p["line"]}"{s.anim("g", .4)}/>')
    marks = [('min', G['min'], 'above'), ('1st pct', G['p01'], 'below'), ('5th', G['p05'], 'above'),
             ('10th', G['p10'], 'below'), ('median', G['median'], 'above')]
    for name, val, side in marks:
        s.add(f'<circle cx="{xs(val):.1f}" cy="{ty}" r="4" fill="{p["ink"]}" stroke="{p["bg"]}" stroke-width="2"><title>{name}: {g2(val)} nats</title></circle>')
        yy = ty - 14 if side == 'above' else ty + 22
        s.text(xs(val), yy, f'{name} {g2(val)}', 'n', 'middle', fill=p['muted'], wrap='f@.6')
    # the two splits
    s.text(36, 250, 'FIRST DIFFERING TOKEN, ALONE AGAINST DSPARK AT 3 DRAFTED', 'cap', wrap='f@.7')
    rowy = {split[0]: 290, split[1]: 328}
    col_a, col_b = p['green'], p['navy']
    p01x = xs(G['p01'])
    s.add(f'<line x1="{p01x:.1f}" y1="260" x2="{p01x:.1f}" y2="{bot}" stroke="{p["muted"]}" stroke-width="1.2" stroke-dasharray="4 3"/>')
    s.text(p01x + 8, bot - 8, 'left of this line: the lowest 1% of positions', 'lab', wrap='f@.9')
    shown = {}
    for k, pid in enumerate(split):
        sm = per[pid]['alone_1_vs_dspark_3']
        ga, gb = sm['a']['gap_nats'], sm['b']['gap_nats']
        y = rowy[pid]
        d = .8 + .15 * k
        s.text(36, y + 4, pid, 'n', wrap=f'f@{d:.2f}')
        s.add(f'<line x1="{xs(min(ga, gb)):.1f}" y1="{y}" x2="{xs(max(ga, gb)):.1f}" y2="{y}" stroke="{p["link"]}" stroke-width="2"{s.anim("s", d)}/>')
        mark(s, 'fill', xs(ga), y, col_a, 5.5, f'{pid}, model alone: {g2(ga)} nats')
        mark(s, 'fill', xs(gb), y, col_b, 5.5, f'{pid}, DSpark verification: {g2(gb)} nats')
        s.text(xs(ga), y - 11, g2(ga), 'nb', 'middle', wrap=f'f@{d:.2f}')
        s.text(xs(gb), y - 11, g2(gb), 'nb', 'middle', wrap=f'f@{d:.2f}')
        s.text(844, y + 4, f'smaller gap at {sm["n_positions_with_smaller_gap_a"]} of {sm["n_positions_pooled"]:,} positions (alone), '
               f'{sm["n_positions_with_smaller_gap_b"]} (DSpark)', 'lab', 'end', wrap=f'f@{d:.2f}')
        shown[pid] = dict(alone=ga, dspark=gb, smaller_alone=sm['n_positions_with_smaller_gap_a'], smaller_dspark=sm['n_positions_with_smaller_gap_b'],
                          positions=sm['n_positions_pooled'], first_diff_pos=sm['first_diff_pos'])
    ly = H - 18
    mark(s, 'fill', 42, ly - 4, col_a, 5.5)
    s.text(54, ly, 'model alone (its own top-2 gap)', 'lab')
    mark(s, 'fill', 290, ly - 4, col_b, 5.5)
    s.text(302, ly, 'DSpark, 3 drafted (its verification step)', 'lab')
    s.add(f'<circle cx="590" cy="{ly - 4}" r="4" fill="{p["ink"]}" stroke="{p["bg"]}" stroke-width="2"/>')
    s.text(602, ly, 'quantile of all gaps', 'lab')
    values['neartie'] = dict(gaps=G, splits=shown)
    return s.render('Top-2 gap at the two first differing tokens',
                    f'Median gap over {G["n"]:,} positions {g2(G["median"])} nats, 1st percentile {g2(G["p01"])}; at the splits: '
                    + '; '.join(f'{k} {g2(x["alone"])} (alone) and {g2(x["dspark"])} (DSpark)' for k, x in shown.items()) + '.')


FIGS = dict(step=step, speedup=speedup, position=position, neartie=neartie)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--static', action='store_true', help='no animation (for previews)')
    ap.add_argument('--out', type=Path, default=HERE)
    a = ap.parse_args()
    v = load()
    a.out.mkdir(parents=True, exist_ok=True)
    values: dict = {}
    for name, fn in FIGS.items():
        for theme in kit.PAL:
            (a.out / f'{name}-{theme}.svg').write_text(fn(theme, a.static, v, values), encoding='utf-8')
    (a.out / 'values.json').write_text(json.dumps(values, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {2 * len(FIGS)} SVGs and values.json to {a.out}')


if __name__ == '__main__':
    main()
