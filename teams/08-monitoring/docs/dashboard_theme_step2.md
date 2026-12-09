# Public Dashboard Theme: Step 2

**Owner:** Team 08 (Monitoring & Records)

**Goal:** One theme for the public training page: colours for light and dark, fonts, chart styles, cards, spacing and a page header with the school name. One page, five hero charts, details below. It must read well on a phone and load fast.

**Preview:** `dashboard_theme_step2_preview.html` (open in a browser). It shows the full page with recorded dry run 2 metrics, the theme in light and dark, and the six background options compared. Times, status and notices on it are sample values.

## 1. What the release pages taught

Colours and fonts were read from each page's stylesheet.

| Page | What it does well | Taken for our theme |
|---|---|---|
| Xiaomi MiMo RL | White or near black page, one blue accent (`#2a78d6`), Inter, monospace numbers, 1 px borders, 6 px radius. Canvas charts with 1.5 px lines, hairline grid, an end marker and a crosshair readout. Red only for "live". | One accent, red reserved for live and alarms, end marker, crosshair. |
| Marin | Warm editorial look, serif headline, light and dark from the same hues, the hero chart carries the story. | Serif title, chosen dark colours (not an automatic flip), one large hero chart. |
| SmolLM playbook | Grid lines at 8% opacity, muted axis text, light and dark switched by CSS variables, generous reading width. | Recessive grid and axes, CSS variables for both themes. |
| OLMo, DeepSeek, Kimi | Benchmark tables with the best score in bold; charts as static images. Pages are app shells with little design to read. | Nothing beyond plain tables. |

## 2. Colours

Light and dark are chosen pairs. The page follows the device setting.

| Role | Light | Dark |
|---|---|---|
| Page | `#f6f6f4` | `#0f1114` |
| Card | `#ffffff` | `#16181d` |
| Header band | `#ffffff`, 1 px rule below | `#08090b`, no rule |
| Border | `#e3e3df` | `#272a31` |
| Grid | `#ecece8` | `#22252b` |
| Ink (titles, values) | `#16181d` | `#ecebe6` |
| Ink 2 (body) | `#4f535c` | `#a9abb2` |
| Ink 3 (labels, ticks) | `#6e727b` | `#868a93` |
| Accent, series 1 | `#3b5bdb` | `#6b86f0` |
| Series 2 | `#f47230` | `#e76624` |
| Series 3 | `#00b894` | `#00a888` |
| Series 4 | `#f2a600` | `#d28e05` |
| Live and alarms only | `#c8382f` | `#f0645b` |

**Checks:**
- **Series colours:** pass the colour blind separation checks in both modes (worst neighbouring pair ΔE 11.8 light, 10.1 dark).
- **Light mode contrast:** series 2 to 4 sit below 3:1 on white, so multi series charts carry direct labels or a legend.
- **Text contrast:** all text inks meet 4.5:1 or better on their surfaces.
- **Background:** option F of six compared in the preview (neutral grey, all white, warm paper, indigo tint, dark header band, deeper dark band).

## 3. Type

- **Title:** Source Serif 4, weight 600, 30 to 46 px. Used for the page title only.
- **Everything else:** Inter 400, 500 and 600, with tabular figures for numbers.
- **Axis ticks and times:** system monospace, 11 to 12 px (no download).
- **Sizes:**
  - stat value: 26 to 38 px
  - card title: 15 px
  - body: 15 to 16 px
  - labels: 12.5 to 13.5 px
  - nothing below 11 px

## 4. Charts

| Part | Rule |
|---|---|
| Lines | 2 px, round joins, accent colour. Noisy series: raw values 1 px at 30% under a smoothed 2 px line. |
| Fill | Soft gradient under single series hero lines: accent at 22% to 0%. |
| Markers | End marker with a 4 px radius and a 2 px ring in the card colour. Evaluation points: 2.5 px dots. No markers on dense training lines. |
| Grid and axes | Horizontal hairlines only, 3 or 4 ticks. No axis box, no vertical grid. Baseline in the border colour. |
| Series | One accent per chart. Extra series take slots 2 to 4 in fixed order; a colour follows the series, never its rank. |
| Events | Restart hairlines are not built. Checkpoints, alarms and restarts appear in the notices feed. |
| Hover | Vertical crosshair, a dot on the line, a small card with value and step. Works with touch. |
| Value | Latest value at the top right of each card. |

## 5. Cards, spacing and layout

- **Cards:** card colour, 1 px border, 12 px radius, 14 to 20 px padding. Light: a 1 px shadow at 3%. Dark: no shadow.
- **Spacing:** 4 px base (4, 8, 12, 16, 20, 24, 32, 48). Grid gap 12 to 20 px. Content up to 1440 px wide.
- **Header:**
  - top line: "The School of AI · ERA V5 Lab" and a data freshness indicator (a live indicator is not built)
  - a one line serif title and a one line intro
  - a run strip: run, status, step, elapsed, start time in IST
- **Page order:**
  1. four stat tiles: held-out bits per byte, tokens trained, step, tokens per second
  2. held-out bits per byte chart (two thirds width) beside the notices
  3. training loss, held-out loss, tokens per second and learning rate, two by two
  4. folded sections: expert balance, tokens per byte by language, step time, step-bucket loss, dataset table, About

## 6. Phone and speed

- **Under 900 px:** tiles two by two, charts in one column.
- **Under 600 px:** chart height 180 px, fewer ticks, shorter labels.
- **Speed:** no framework. Inline CSS and script, two font files with `font-display: swap`, one data file thinned to about 250 points per line. Target: under 200 KB on first load.

## 7. Open points

| Point | Ask |
|---|---|
| Dry run 2 held-out bits per byte barely falls (2.16 to 2.06, noisy), and held-out loss ends at 9.8 nats per token against 5.5 for training loss. Check the validation numbers before they go on a public page. | Team 08 with Team 05 and Team 09 |
| Title, intro and chart descriptions in the preview are placeholders. | Team 11 |
| Step 4 chooses Grafana or a custom page. Grafana public dashboards cannot load these fonts or this header, and local tests broke tabs, `$run` and header links. The theme fits a custom page reading the same data. | Team 08, then TSAI |

## 8. Sources

- Xiaomi MiMo RL: https://mimo.xiaomi.com/rl/ (stylesheet and chart script)
- Marin: https://marin.community/ (theme stylesheet)
- SmolLM playbook: https://huggingfacetb-smol-training-playbook.hf.space/ (data visualisation stylesheet)
- OLMo: https://allenai.org/olmo ; DeepSeek: https://api-docs.deepseek.com/news/news250120 ; Kimi K2: https://moonshotai.github.io/Kimi-K2/
- Step 1 comparison: `dashboard_references_step1.md`
