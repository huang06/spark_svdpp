"""Draw flow.svg, the animation in the README. Run: uv run docs/images/make_flow.py.

Everything in the picture is always at the same place. Only opacity changes, and dots move along the lines.
The styles without animation describe the still picture that is shown with ``prefers-reduced-motion``.

The numbers and movies come from one run of the demo in docs/engines.md on 2026-12-23, with 16 CPU cores and
Compose's default settings except DRIVER_MEMORY=2g:

    docker compose run --rm lake import /input/ratings.parquet
    docker compose run --rm lake import-movies /input/ml-100k/u.item
    docker compose run --rm lake train                             # run 1
    docker compose run --rm lake train --factors 50 --epochs 20    # run 2

- RATINGS: the first lines of data/ml-100k/u.data (user and rating).
- N_RATINGS and N_BLOCKS: "training on 100000 ratings, 943 users, 1682 items in 16 blocks" in the log of
  ``train``. The number of blocks is the number of CPU cores.
- Run.rmse: "epoch 1/20: training RMSE 1.0679" and so on, in the same log.
- Run.movies: the first 3 of the 10 rows of examples/top_k.sql after each run. Spark, Trino and DuckDB gave
  the same rows. The titles are shortened here: no year, and no "The" at the end.
- Run.top_k_rows: the rows of ``top_k`` after the run. Each run adds 943 users x 10 movies.

SQL is a short form of examples/top_k.sql.
"""

from dataclasses import dataclass
from html import escape
from pathlib import Path

OUTPUT = Path(__file__).with_name('flow.svg')


# --- Data ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Run:
    """One run of ``lake train``."""

    name: str
    factors: int
    rmse: list[float]
    top_k_rows: str
    movies: list[tuple[str, str]]


RATINGS = [(196, 3), (186, 3), (22, 1), (244, 2), (166, 1)]
N_RATINGS = '100,000'
N_BLOCKS = 16
# fmt: off
RUN_1 = Run(
    'run 1', 32,
    [1.0679, 1.0259, 1.0080, 0.9952, 0.9845, 0.9754, 0.9671, 0.9595, 0.9525, 0.9459,
     0.9399, 0.9342, 0.9288, 0.9236, 0.9187, 0.9143, 0.9098, 0.9056, 0.9014, 0.8976],
    '9,430',
    [('4.31', 'L.A. Confidential'), ('4.29', 'Shawshank Redemption'), ('4.28', 'Star Wars')],
)
RUN_2 = Run(
    'run 2', 50,
    [1.0700, 1.0254, 1.0059, 0.9917, 0.9798, 0.9695, 0.9602, 0.9516, 0.9437, 0.9362,
     0.9293, 0.9228, 0.9165, 0.9105, 0.9047, 0.8994, 0.8941, 0.8890, 0.8839, 0.8792],
    '18,860',
    [('4.37', "Schindler's List"), ('4.31', 'Usual Suspects'), ('4.30', 'Casablanca')],
)
# fmt: on

# --- Texts and times in seconds -----------------------------------------------------------------------------

END = 28
STEPS = [  # name, start, caption
    ('Import', 0, f'Import {N_RATINGS} ratings'),
    ('Train', 5, 'Spark trains SVD++ in parallel'),
    ('Publish', 11, 'Publish when complete'),
    ('Query', 15, 'Same SQL, same answer'),
    ('Retrain', 21, 'Retrain: no copy, no restart'),
]
STILL_CAPTION = 'One result, read by three engines'
SQL = 'SELECT rank, title, predicted_rating … WHERE u = 196'

FADE = 0.3
IMPORTED = 4.0
TRAIN_1, TRAINED_1 = 6.8, 10.6
RECORDED_1, WRITTEN_1, PUBLISHED_1 = 11.7, 13.2, 14.0
ASKED_1, ANSWERED_1 = 15.4, 18.0
TRAIN_2, TRAINED_2 = 21.9, 23.1
RECORDED_2, WRITTEN_2, PUBLISHED_2 = 23.2, 23.9, 24.3
ASKED_2, ANSWERED_2 = 24.4, 25.1

# --- Style --------------------------------------------------------------------------------------------------

WIDTH, HEIGHT = 830, 648
LIGHT = {
    'page': '#ffffff',
    'card': '#f6f8fa',
    'line': '#d0d7de',
    'text': '#1f2328',
    'soft': '#59636e',
    'accent': '#0969da',
    'on': '#ffffff',
}
DARK = {
    'page': '#0d1117',
    'card': '#161b22',
    'line': '#3d444d',
    'text': '#f0f6fc',
    'soft': '#9198a1',
    'accent': '#58a6ff',
    'on': '#0d1117',
}
STYLE = """
text { font-family: system-ui, -apple-system, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif;
  font-size: 16px; fill: var(--text) }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, "Liberation Mono", monospace;
  font-size: 17px }
.bold { font-weight: 600 }
.title { font-size: 22px; font-weight: 600 }
.caption { font-size: 29px; font-weight: 600 }
.big { font-size: 18px }
.movie { font-size: 17px }
.soft { fill: var(--soft) }
.accent { fill: var(--accent) }
.on { fill: var(--on) }
.line { fill: var(--line) }
.page { fill: var(--page); stroke: var(--line) }
.card { fill: var(--card); stroke: var(--line) }
.inner { fill: var(--page); stroke: var(--line) }
.active { fill: none; stroke: var(--accent); stroke-width: 2 }
.wire { fill: none; stroke: var(--line); stroke-width: 2 }
.curve { fill: none; stroke: var(--accent); stroke-width: 3; stroke-linecap: round; stroke-linejoin: round }
.old { stroke: var(--soft); stroke-width: 2 }
.dots { fill: none; stroke: var(--accent); stroke-width: 7; stroke-linecap: round; stroke-dasharray: 0 20;
  animation: dots .5s linear infinite }
@keyframes dots { from { stroke-dashoffset: 20 } to { stroke-dashoffset: 0 } }
.off { opacity: 0 }
"""


class Drawing:
    """The elements of the picture and the keyframes that they use."""

    def __init__(self) -> None:
        self.body: list[str] = []
        self.keyframes: dict[str, str] = {}

    def add(self, *elements: str) -> None:
        """Add elements on top of the others."""
        self.body += elements

    def animate(self, prop: str, points: list[tuple[float, float]]) -> str:
        """Return a CSS class that moves a property through (time, value) points."""
        frames = ''.join(f'{time / END:.3%}{{{prop}:{value:g}}}' for time, value in points)
        frames = frames.replace('.000%', '%')
        return 'a ' + self.keyframes.setdefault(frames, f'k{len(self.keyframes)}')

    def show(self, start: float, end: float, *elements: str, still: bool = False) -> None:
        """Add elements that are visible from start to end, and in the still picture if ``still``."""
        points = [(start, 0), (start + FADE, 1), (end - FADE, 1), (end, 0)]
        points = [(0, 0)] * (start > 0) + points + [(END, 0)] * (end < END)
        self.group(points, *elements, still=still)

    def group(self, points: list[tuple[float, float]], *elements: str, still: bool) -> None:
        """Add elements with an opacity that follows the points."""
        name = self.animate('opacity', points) + ('' if still else ' off')
        self.add(f'<g class="{name}">', *elements, '</g>')

    def flow(self, start: float, end: float, *paths: str) -> None:
        """Move dots along paths."""
        self.show(start, end, *(f'<path class="dots" d="{path}"/>' for path in paths))

    def svg(self) -> str:
        """Return the file."""
        colors = [';'.join(f'--{name}:{value}' for name, value in theme.items()) for theme in (LIGHT, DARK)]
        frames = '\n'.join(
            f'@keyframes {name}{{{points}}}.{name}{{animation-name:{name}}}'
            for points, name in self.keyframes.items()
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" \
width="{WIDTH}" height="{HEIGHT}" role="img" aria-labelledby="title">
<title id="title">Ratings are imported, Spark trains, and Spark, Trino and DuckDB read the same result</title>
<!-- Generated by make_flow.py. Do not edit. -->
<style>
svg {{ {colors[0]} }}
@media (prefers-color-scheme: dark) {{ svg {{ {colors[1]} }} }}
{STYLE.strip()}
.a {{ animation: {END}s linear infinite }}
{frames}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important }} .still {{ opacity: 1 }} }}
</style>
{'\n'.join(self.body)}
</svg>
"""


def text(x: float, y: float, content: str, style: str = '', anchor: str = 'start', width: int = 0) -> str:
    """Return a text. ``width`` makes it exactly that wide in every font."""
    options = f' class="{style}"' if style else ''
    options += f' text-anchor="{anchor}"' if anchor != 'start' else ''
    options += f' textLength="{width}" lengthAdjust="spacingAndGlyphs"' if width else ''
    return f'<text x="{x:g}" y="{y:g}"{options}>{escape(content, quote=False)}</text>'


def box(x: float, y: float, width: float, height: float, style: str, radius: float = 8) -> str:
    """Return a rectangle with round corners."""
    return (
        f'<rect class="{style}" x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" rx="{radius:g}"/>'
    )


def arrow(x: float, y: float, direction: str) -> str:
    """Return an arrow head with its tip at (x, y)."""
    back = {'right': 'l-9 -6v12z', 'left': 'l9 -6v12z', 'down': 'l-6 -9h12z', 'up': 'l-6 9h12z'}[direction]
    return f'<path class="line" d="M{x:g} {y:g}{back}"/>'


# --- Parts of the picture, from top to bottom ---------------------------------------------------------------

CARD_Y, CARD_HEIGHT = 116, 248
RATINGS_X, RATINGS_WIDTH = 20, 160
SPARK_X, SPARK_WIDTH = 225, 280
STORE_X, STORE_WIDTH = 560, 250
TABLES = {'ratings': 214, 'runs': 268, 'top_k': 322}  # the middle of each row

ENGINES = ['Spark', 'Trino', 'DuckDB']
ENGINE_Y, ENGINE_WIDTH, ENGINE_HEIGHT = 406, 256, 150
ENGINE_X = [20, 287, 554]
SQL_Y = 588


def draw_steps(d: Drawing) -> None:
    """Draw the progress row and the captions."""
    ends = [start for _, start, _ in STEPS[1:]] + [END]
    for n, ((name, start, caption), end) in enumerate(zip(STEPS, ends, strict=True)):
        x = 20 + n * 160
        label = f'{n + 1}  {name}'
        d.add(box(x, 18, 150, 36, 'card', 18), text(x + 75, 42, label, 'big soft', 'middle'))
        # The same weight as below, so that the two labels stay on top of each other while they fade.
        d.show(start, end, box(x, 18, 150, 36, 'accent', 18), text(x + 75, 42, label, 'big on', 'middle'))
        d.show(start, end, text(WIDTH / 2, 94, caption, 'caption', 'middle'))
    d.add(f'<g class="off still">{text(WIDTH / 2, 94, STILL_CAPTION, "caption", "middle")}</g>')


def draw_ratings(d: Drawing) -> None:
    """Draw the input and its way through Spark into the table."""
    d.add(
        box(RATINGS_X, CARD_Y, RATINGS_WIDTH, CARD_HEIGHT, 'card'),
        text(RATINGS_X + 14, CARD_Y + 32, 'Ratings', 'title'),
        text(RATINGS_X + 14, CARD_Y + 56, 'MovieLens 100K', 'soft'),
    )
    for n, (user, rating) in enumerate(RATINGS):
        y = CARD_Y + 96 + n * 32
        d.add(
            text(RATINGS_X + 14, y, f'user {user}'),
            text(RATINGS_X + 126, y, str(rating), 'bold', 'end'),
            f'<path class="line" d="M{RATINGS_X + 138} {y - 13}l2.2 4.8 5.2.6-3.9 3.5 1.1 5.2-4.6-2.6-4.6 2.6'
            '1.1-5.2-3.9-3.5 5.2-.6z"/>',
        )
    y = TABLES['ratings']
    start, end = RATINGS_X + RATINGS_WIDTH, SPARK_X
    d.add(f'<path class="wire" d="M{start} {y}H{end - 6}"/>', arrow(end - 2, y, 'right'))
    d.flow(0.5, 3.6, f'M{start + 6} {y}H{end - 8}')


def draw_spark(d: Drawing) -> None:
    """Draw the training: blocks in parallel, the average of the item parameters and the error."""
    left, right = SPARK_X + 14, SPARK_X + SPARK_WIDTH - 14
    d.add(
        box(SPARK_X, CARD_Y, SPARK_WIDTH, CARD_HEIGHT, 'card'),
        text(left, CARD_Y + 32, 'Spark', 'title'),
    )
    d.show(0.7, IMPORTED, box(SPARK_X, CARD_Y, SPARK_WIDTH, CARD_HEIGHT, 'active'))
    d.show(STEPS[1][1], TRAINED_1 + 0.4, box(SPARK_X, CARD_Y, SPARK_WIDTH, CARD_HEIGHT, 'active'))
    d.show(STEPS[4][1], TRAINED_2 + 0.3, box(SPARK_X, CARD_Y, SPARK_WIDTH, CARD_HEIGHT, 'active'))
    for run, start, end in ((RUN_1, STEPS[1][1], STEPS[4][1]), (RUN_2, STEPS[4][1], END)):
        style = 'bold accent' if run is RUN_2 else 'soft'
        d.show(
            start, end, text(right, CARD_Y + 31, f'{run.factors} factors', style, 'end'), still=run is RUN_2
        )

    # Each round lights the blocks together, then the average.
    top = CARD_Y + 50
    squares = [(left + n % 8 * 17, top + n // 8 * 17) for n in range(N_BLOCKS)]
    average = (right - 96, top, 96, 30)
    d.add(*(box(x, y, 13, 13, 'line', 3) for x, y in squares))
    d.add(
        text(left, top + 50, f'{N_BLOCKS} user blocks', 'soft'),
        f'<path class="wire" d="M{left + 136} {top + 15}h12"/>',
        arrow(right - 99, top + 15, 'right'),
        box(*average, 'inner', 6),
        text(right - 48, top + 21, 'average', '', 'middle'),
        text(right, top + 50, 'item params', 'soft', 'end'),
    )
    blocks, averages = [(0.0, 0.0)], [(0.0, 0.0)]
    for start, end, rounds in ((TRAIN_1, TRAINED_1, 4), (TRAIN_2, TRAINED_2, 1)):
        length = (end - start) / rounds
        for n in range(rounds):
            t = start + n * length
            blocks += [(t + k * length, v) for k, v in ((0, 0), (0.25, 1), (0.45, 1), (0.65, 0))]
            averages += [(t + k * length, v) for k, v in ((0.45, 0), (0.65, 1), (0.8, 1), (1, 0))]
    d.group([*blocks, (END, 0)], *(box(x, y, 13, 13, 'accent', 3) for x, y in squares), still=True)
    d.group([*averages, (END, 0)], box(*average, 'active', 6), still=False)

    # The error curves share one scale.
    x0, x1, y0, y1 = left, right - 50, CARD_Y + 142, CARD_Y + 210
    high, low = max(RUN_1.rmse + RUN_2.rmse), min(RUN_1.rmse + RUN_2.rmse)
    d.add(
        f'<path class="wire" d="M{x0} {y1 + 8}H{right}"/>',
        text(right, y0 - 6, 'training error', 'soft', 'end'),
        text(x0, y1 + 28, f'{len(RUN_1.rmse)} epochs', 'soft'),
    )

    def curve(run: Run, start: float, end: float, style: str = '') -> str:
        points = [
            (x0 + 2 + (x1 - x0 - 2) * n / (len(run.rmse) - 1), y0 + (y1 - y0) * (high - error) / (high - low))
            for n, error in enumerate(run.rmse)
        ]
        path = 'M' + ' '.join(f'{x:.1f} {y:.1f}' for x, y in points)
        # Round caps would show a dot before the curve starts, so it starts with a gap longer than itself.
        draw = d.animate('stroke-dashoffset', [(0, 1.05), (start, 1.05), (end, 0), (END, 0)])
        return f'<path class="curve {style} {draw}" pathLength="1" stroke-dasharray="1 2" d="{path}"/>'

    def last(run: Run) -> str:
        y = y0 + (y1 - y0) * (high - run.rmse[-1]) / (high - low)
        return text(right, y + 3, f'{run.rmse[-1]:.2f}', 'bold accent', 'end')

    # Both runs start at the same rounded error.
    d.show(TRAIN_1, END, text(x0, y0 - 6, f'{RUN_1.rmse[0]:.2f}', 'soft'), still=True)
    d.show(TRAIN_1, STEPS[4][1] + FADE, curve(RUN_1, TRAIN_1, TRAINED_1))
    d.show(TRAINED_1, STEPS[4][1], last(RUN_1))
    d.show(STEPS[4][1], END, curve(RUN_1, TRAIN_1, TRAINED_1, 'old'), still=True)
    d.show(TRAIN_2, END, curve(RUN_2, TRAIN_2, TRAINED_2), still=True)
    d.show(TRAINED_2, END, last(RUN_2), still=True)


def draw_store(d: Drawing) -> None:
    """Draw the storage with its tables, and the data that Spark reads and writes."""
    d.add(
        box(STORE_X, CARD_Y, STORE_WIDTH, CARD_HEIGHT, 'card'),
        text(STORE_X + 14, CARD_Y + 32, 'RustFS', 'title'),
        text(STORE_X + 14, CARD_Y + 56, 'storage + Iceberg catalog', 'soft'),
    )
    row = {name: (STORE_X + 12, y - 22, STORE_WIDTH - 24, 44) for name, y in TABLES.items()}
    start, end = SPARK_X + SPARK_WIDTH, STORE_X
    for name, y in TABLES.items():
        d.add(
            box(*row[name], 'inner', 6),
            text(STORE_X + 24, y + 6, name, 'mono'),
            f'<path class="wire" d="M{start + 6} {y}H{end - 6}"/>',
            arrow(end - 2, y, 'right'),
        )
    d.add(arrow(start + 2, TABLES['ratings'], 'left'))

    def status(name: str, begin: float, until: float, content: str, style: str = 'soft', still: bool = False):
        label = text(STORE_X + STORE_WIDTH - 24, TABLES[name] + 6, content, style, 'end')
        d.show(begin, until, label, still=still)

    def highlight(name: str, begin: float, until: float) -> None:
        d.show(begin, until, box(*row[name], 'active', 6))

    status('ratings', 0, IMPORTED, 'empty')
    status('ratings', IMPORTED, END, f'{N_RATINGS} rows', '', still=True)
    highlight('ratings', IMPORTED, STEPS[1][1] + 0.3)
    status('runs', 0, RECORDED_1, 'empty')
    status('runs', RECORDED_1, PUBLISHED_1, 'run 1 not ready')
    status('runs', PUBLISHED_1, RECORDED_2, 'run 1 published', 'bold accent')
    status('runs', RECORDED_2, PUBLISHED_2, 'run 2 not ready')
    status('runs', PUBLISHED_2, END, 'run 2 published', 'bold accent', still=True)
    highlight('runs', PUBLISHED_1, STEPS[3][1] + 0.3)
    highlight('runs', PUBLISHED_2, ANSWERED_2 + 0.6)
    status('top_k', 0, WRITTEN_1, 'empty')
    status('top_k', WRITTEN_1, WRITTEN_2, f'{RUN_1.top_k_rows} rows', '')
    status('top_k', WRITTEN_2, END, f'{RUN_2.top_k_rows} rows', '', still=True)

    write = {name: f'M{start + 10} {y}H{end - 8}' for name, y in TABLES.items()}
    read = f'M{end - 10} {TABLES["ratings"]}H{start + 8}'
    d.flow(0.9, IMPORTED, write['ratings'])
    d.flow(5.2, TRAIN_1, read)
    d.flow(STEPS[4][1] + 0.1, TRAIN_2, read)
    for trained, recorded, written, published in (
        (STEPS[2][1], RECORDED_1, WRITTEN_1, PUBLISHED_1),
        (TRAINED_2 - 0.5, RECORDED_2, WRITTEN_2, PUBLISHED_2),
    ):
        d.flow(trained, recorded + 0.1, write['runs'])
        d.flow(recorded, written + 0.1, write['top_k'])
        d.flow(written - 0.1, published + 0.1, write['runs'])


def draw_engines(d: Drawing) -> None:
    """Draw the engines with their results, the SQL and the way of the data."""
    bottom, middle = CARD_Y + CARD_HEIGHT, (CARD_Y + CARD_HEIGHT + ENGINE_Y) / 2
    source = ENGINE_X[2] + ENGINE_WIDTH / 2
    down, up = [], []
    for x in ENGINE_X:
        center = x + ENGINE_WIDTH / 2
        turn = '' if center == source else f'V{middle:g}H{center:g}'
        d.add(
            f'<path class="wire" d="M{source:g} {bottom}{turn}V{ENGINE_Y - 6}"/>',
            f'<path class="wire" d="M{center:g} {SQL_Y}V{ENGINE_Y + ENGINE_HEIGHT + 6}"/>',
        )
        down.append(f'M{source:g} {bottom + 6}{turn}V{ENGINE_Y - 8}')
        up.append(f'M{center:g} {SQL_Y - 5}V{ENGINE_Y + ENGINE_HEIGHT + 6}')
    for name, x in zip(ENGINES, ENGINE_X, strict=True):
        center = x + ENGINE_WIDTH / 2
        d.add(
            arrow(center, ENGINE_Y - 2, 'down'),
            arrow(center, ENGINE_Y + ENGINE_HEIGHT + 2, 'up'),
            box(x, ENGINE_Y, ENGINE_WIDTH, ENGINE_HEIGHT, 'card'),
            text(x + 14, ENGINE_Y + 32, name, 'title'),
        )
    d.add(
        box(20, SQL_Y, 790, 42, 'card'),
        text(34, SQL_Y + 27, 'Same SQL', 'big bold'),
        text(WIDTH - 34, SQL_Y + 27, SQL, 'mono', 'end'),
    )

    rows = [ENGINE_Y + 66 + n * 32 for n in range(len(RUN_1.movies))]
    d.show(0, ANSWERED_1, *(box(x + 14, y - 10, 150, 8, 'line', 4) for x in ENGINE_X for y in rows))
    for run, start, end in ((RUN_1, ANSWERED_1, ANSWERED_2), (RUN_2, ANSWERED_2, END)):
        new = run is RUN_2
        elements = []
        for x in ENGINE_X:
            elements.append(
                text(x + ENGINE_WIDTH - 14, ENGINE_Y + 31, run.name, 'bold accent' if new else 'soft', 'end')
            )
            for y, (rating, movie) in zip(rows, run.movies, strict=True):
                width = 178 if len(movie) > 18 else 0
                elements.append(text(x + 14, y, rating, 'movie bold accent' if new else 'movie bold'))
                elements.append(text(x + 64, y, movie, 'movie', width=width))
        d.show(start, end, *elements, still=new)
    for asked, answered in ((ASKED_1, ANSWERED_1), (ASKED_2, ANSWERED_2)):
        reading = asked + (answered - asked) * 0.45
        d.show(asked - 0.2, answered, box(20, SQL_Y, 790, 42, 'active'))
        d.flow(asked, reading + 0.1, *up)
        d.flow(reading, answered + 0.2, *down)


def main() -> None:
    """Write the file."""
    d = Drawing()
    d.add(box(0.5, 0.5, WIDTH - 1, HEIGHT - 1, 'page', 12))
    draw_steps(d)
    draw_ratings(d)
    draw_spark(d)
    draw_store(d)
    draw_engines(d)
    OUTPUT.write_text(d.svg(), encoding='utf-8')


if __name__ == '__main__':
    main()
