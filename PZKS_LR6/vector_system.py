# -*- coding: utf-8 -*-
"""
ПЗКС, лабораторна робота №5.
Програмна модель векторної паралельної системи та визначення часу виконання
арифметичного виразу.

Варіант 90: векторна система —
    2 блоки додавання-віднімання, 1 блок множення, 1 блок ділення.

Модель. Векторний процесор складається з однофункціональних конвеєрних
пристроїв (блоків). Блок виконує операції лише свого типу; кількість шарів
(ступенів) конвеєра дорівнює тривалості операції в тактах. У кожному такті
блок може прийняти на перший шар одну нову операцію, тому в ньому одночасно
можуть виконуватися кілька операцій на різних шарах. Операція може почати
виконання лише тоді, коли обчислені всі її операнди (результати попередніх
операцій дерева паралельної форми ЛР2).

У кожному такті готові до виконання операції розподіляються по вільних блоках
відповідного типу в порядку пріоритету — довжини критичного шляху від
операції до кореня дерева (першими виконуються операції, від яких залежить
найдовший ланцюжок наступних обчислень).

Показники:
    Tp  — час виконання виразу в системі (такти);
    T1  — час послідовного виконання на одному універсальному процесорі
          (сума тривалостей усіх операцій);
    Kп  = T1 / Tp — коефіцієнт прискорення;
    E   = Kп / P  — ефективність, P — кількість блоків системи.

Запуск:
    python vector_system.py "вираз"
    python vector_system.py "вираз" --times "+=1,-=1,*=2,/=4" --units "add=2,mul=1,div=1"
    python vector_system.py "вираз" --no-pipeline     блоки без конвеєризації
    python vector_system.py "вираз" --png gantt.png   часова діаграма (matplotlib)
    python vector_system.py --tests
"""
import sys

from analyzer import analyze, render as render_lab1, color_enabled, console_out
from parallel_tree import (SyntaxParser, normalize, simplify, build, stats, tree_str,
                           all_nodes, draw_ascii, const_value)

# --------------------------------------------------------------------------
#                       Параметри системи (варіант 90)
# --------------------------------------------------------------------------
UNITS = {"add": 2, "mul": 1, "div": 1}              # кількість блоків кожного типу
TIMES = {"+": 1, "-": 1, "*": 2, "/": 4}            # тривалість операцій (тактів = шарів)
UNIT_NAMES = {"add": "Додавання-віднімання", "mul": "Множення", "div": "Ділення",
              "func": "Функції"}
SHORT = {"add": "+/-", "mul": "*", "div": "/", "func": "f"}


def unit_type(op):
    if op in ("+", "-", "neg"):
        return "add"
    if op == "*":
        return "mul"
    if op == "/":
        return "div"
    return "func"


def op_time(op, times):
    if op == "neg":
        return times["-"]
    if op == "func":
        return times.get("f", 0)
    return times[op]


# --------------------------------------------------------------------------
#                       Операції дерева паралельної форми
# --------------------------------------------------------------------------

class Op:
    def __init__(self, node, times):
        self.node = node
        self.op = node.op
        self.sym = "-" if node.op == "neg" else node.label if node.op == "func" else node.op
        self.type = unit_type(node.op)
        self.time = op_time(node.op, times)
        self.tier = node.height
        self.id = 0
        self.args = []            # Op або назва листа
        self.parent = None
        self.prio = 0             # критичний шлях до кореня (з урахуванням тривалості)
        self.start = self.end = None
        self.unit = None

    def operands(self):
        return [a if isinstance(a, str) else f"#{a.id}" for a in self.args]

    def text(self):
        a = self.operands()
        if self.op == "neg":
            return f"-{a[0]}"
        if self.op == "func":
            return f"{self.sym}({', '.join(a)})"
        return f"{a[0]} {self.sym} {a[1]}"


def collect_ops(tree, times):
    """Операції дерева, пронумеровані по ярусах (зліва направо)."""
    ops, by_node = [], {}

    def walk(n, depth_order):
        if n.op is None:
            return n.label
        op = Op(n, times)
        by_node[n.id] = op
        op.args = [walk(c, depth_order) for c in n.children]
        for a in op.args:
            if isinstance(a, Op):
                a.parent = op
        depth_order.append(op)
        return op
    order = []
    walk(tree, order)
    # нумерація: за ярусами, у межах ярусу — в порядку обходу (зліва направо)
    pos = {id(o): i for i, o in enumerate(order)}
    ops = sorted(order, key=lambda o: (o.tier, pos[id(o)]))
    for i, o in enumerate(ops, 1):
        o.id = i
    # пріоритет: найдовший шлях (у тактах) від операції до кореня
    for o in sorted(ops, key=lambda o: -o.tier):
        o.prio = o.time + (o.parent.prio if o.parent else 0)
    return ops


# --------------------------------------------------------------------------
#                            Моделювання системи
# --------------------------------------------------------------------------

class Unit:
    def __init__(self, typ, k, latency):
        self.type, self.k, self.latency = typ, k, latency
        self.name = f"{SHORT[typ]}{k}"
        self.accepted = {}        # такт -> операція, що надійшла на перший шар
        self.busy_until = 0       # для режиму без конвеєризації


def simulate(ops, units=UNITS, times=TIMES, pipeline=True):
    """Потактове моделювання. Повертає (Tp, список блоків, протокол по тактах)."""
    for o in ops:
        o.start = o.end = o.unit = None
    need = {o.type for o in ops}
    for t in need:
        if units.get(t, 0) == 0:
            raise ValueError(f"У системі немає блоків для операцій типу «{UNIT_NAMES[t]}»")
    blocks = []
    for typ in ("add", "mul", "div", "func"):
        lat = {"add": times["+"], "mul": times["*"], "div": times["/"], "func": times.get("f", 0)}[typ]
        for k in range(1, units.get(typ, 0) + 1):
            blocks.append(Unit(typ, k, lat))

    log = []
    left = list(ops)
    t = 0
    while left:
        t += 1
        if t > 10000:
            raise RuntimeError("моделювання не завершилося")
        ready = [o for o in left
                 if all(isinstance(a, str) or (a.end is not None and a.end < t) for a in o.args)]
        events = []
        for typ in ("add", "mul", "div", "func"):
            cand = sorted((o for o in ready if o.type == typ), key=lambda o: (-o.prio, o.id))
            for b in (b for b in blocks if b.type == typ):
                if not cand:
                    break
                if not pipeline and b.busy_until >= t:
                    continue
                o = cand.pop(0)
                o.start, o.end, o.unit = t, t + o.time - 1, b
                b.accepted[t] = o
                b.busy_until = o.end
                left.remove(o)
                events.append(o)
        waiting = [o for o in ready if o.start is None]
        log.append((t, events, waiting))
    Tp = max(o.end for o in ops) if ops else 0
    return Tp, blocks, log


def critical_path(ops):
    return max((o.prio for o in ops), default=0)


# --------------------------------------------------------------------------
#                                 Виведення
# --------------------------------------------------------------------------

def diagram(blocks, ops, Tp):
    """Часова діаграма конвеєрів: рядки — шари блоків, стовпці — такти."""
    w = max(3, len(str(len(ops))) + 2)
    head = " " * 14 + "".join(f"{t:>{w}}" for t in range(1, Tp + 1))
    lines = ["Такт:" + head[5:], " " * 14 + "-" * (w * Tp)]
    for b in blocks:
        for s in range(1, b.latency + 1):
            row = []
            for t in range(1, Tp + 1):
                o = b.accepted.get(t - s + 1)
                row.append(f"{'#' + str(o.id) if o else '.':>{w}}")
            lab = f"{b.name} шар {s}" if b.latency > 1 else f"{b.name}"
            lines.append(f"{lab:<14}" + "".join(row))
        lines.append("")
    return "\n".join(lines).rstrip()


def save_gantt(blocks, ops, Tp, path, title=""):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Rectangle
    except ImportError:
        print("  (matplotlib не встановлено — діаграму не збережено)")
        return False
    colors = {"add": "#cfe3f7", "mul": "#fde2c2", "div": "#d9ecd0", "func": "#e7d9f2"}
    edge = {"add": "#3b6ea8", "mul": "#c47a1d", "div": "#4c8a3a", "func": "#7a4fa3"}
    rows = []
    for b in blocks:
        for s in range(1, b.latency + 1):
            rows.append((b, s))
    fig_h = 0.42 * len(rows) + 1.2
    fig_w = max(6, 0.5 * Tp + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
    for r, (b, s) in enumerate(rows):
        y = len(rows) - 1 - r
        for t in range(1, Tp + 1):
            o = b.accepted.get(t - s + 1)
            if o:
                ax.add_patch(Rectangle((t - 1, y), 1, 1, facecolor=colors[b.type],
                                       edgecolor=edge[b.type], lw=1))
                ax.text(t - 0.5, y + 0.5, str(o.id), ha="center", va="center", fontsize=8)
            else:
                ax.add_patch(Rectangle((t - 1, y), 1, 1, facecolor="white", edgecolor="#dddddd", lw=0.5))
    ax.set_xlim(0, Tp)
    ax.set_ylim(0, len(rows))
    ax.set_xticks([t - 0.5 for t in range(1, Tp + 1)])
    ax.set_xticklabels([str(t) for t in range(1, Tp + 1)], fontsize=8)
    ax.set_yticks([len(rows) - 1 - r + 0.5 for r in range(len(rows))])
    ax.set_yticklabels([f"{b.name} шар {s}" if b.latency > 1 else b.name for b, s in rows], fontsize=8)
    ax.set_xlabel("Такт", fontsize=9)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def tacts(n):
    """Узгодження слова «такт» з числом."""
    if n % 10 == 1 and n % 100 != 11:
        return f"{n} такт"
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return f"{n} такти"
    return f"{n} тактів"


def parse_kv(s, cast=int):
    d = {}
    for part in s.split(","):
        k, v = part.split("=")
        d[k.strip()] = cast(v)
    return d


def process(expr, units=UNITS, times=TIMES, pipeline=True, simplify_on=True, png=None,
            out=print, show_tree=True):
    out(f"Вираз: {expr}")
    tokens, errors, _ = analyze(expr)
    if errors:
        out("Вираз містить помилки (ЛР1):")
        out(render_lab1(expr, errors, color=False))
        return None
    ast = SyntaxParser(tokens).parse()
    norm = normalize(ast)
    if simplify_on:
        errs = []
        s = simplify(norm, errs)
        if errs:
            out("Ділення на нуль (див. ЛР2) — моделювання неможливе.")
            return None
        if const_value(s) is None:
            norm = s
    tree = build(norm)
    h, n, tiers = stats(tree)
    P = sum(units.values())

    out("\n1) Конфігурація векторної системи:")
    for typ in ("add", "mul", "div", "func"):
        if units.get(typ):
            lat = {"add": times["+"], "mul": times["*"], "div": times["/"], "func": times.get("f", 0)}[typ]
            out(f"   {UNIT_NAMES[typ]:<22} блоків: {units[typ]}, шарів (тактів на операцію): {lat}")
    out(f"   Усього блоків P = {P}; режим: {'конвеєрні блоки' if pipeline else 'блоки без конвеєризації'}")

    out(f"\n2) Дерево паралельної форми (ЛР2): висота {h}, операцій {n}")
    out(f"   {tree_str(tree)}")
    if show_tree:
        out("")
        out(draw_ascii(tree))

    ops = collect_ops(tree, times)
    try:
        Tp_alt, _, _ = simulate(ops, units, times, not pipeline)     # для порівняння
        Tp, blocks, log = simulate(ops, units, times, pipeline)
    except ValueError as e:
        out(f"\nПОМИЛКА: {e}")
        return None

    out("\n3) Операції та розклад їх виконання:")
    out(f"   {'№':>3}  {'операція':<16} {'ярус':>4} {'тип':>4} {'t':>2} {'пріор.':>6}  {'блок':<5} {'початок':>7} {'кінець':>6}")
    for o in ops:
        out(f"   {'#' + str(o.id):>3}  {o.text():<16} {o.tier:>4} {SHORT[o.type]:>4} {o.time:>2} {o.prio:>6}  "
            f"{o.unit.name:<5} {o.start:>7} {o.end:>6}")

    out("\n4) Часова діаграма роботи блоків (номер операції на шарі конвеєра):")
    out(diagram(blocks, ops, Tp))

    T1 = sum(o.time for o in ops)
    Tcp = critical_path(ops)
    K = T1 / Tp if Tp else 0
    E = K / P if P else 0
    out("\n5) Результати:")
    out(f"   Час виконання в системі          Tp  = {tacts(Tp)}")
    out(f"   Час послідовного виконання       T1  = {tacts(T1)} (сума тривалостей {n} операцій)")
    out(f"   Нижня межа (критичний шлях)      Tкр = {tacts(Tcp)} (необмежена кількість блоків)")
    out(f"   Коефіцієнт прискорення           Kп = T1/Tp = {T1}/{Tp} = {K:.3f}")
    out(f"   Ефективність                     E  = Kп/P = {K:.3f}/{P} = {E:.3f}")
    out(f"   Для порівняння: {'без конвеєризації блоків' if pipeline else 'з конвеєрними блоками'} "
        f"Tp = {tacts(Tp_alt)}")
    out("   Завантаженість блоків (частка тактів, у яких блок виконує хоча б одну операцію):")
    for b in blocks:
        busy = sum(1 for t in range(1, Tp + 1)
                   if any(o.unit is b and o.start <= t <= o.end for o in ops))
        cnt = sum(1 for o in ops if o.unit is b)
        out(f"      {b.name:<5} операцій {cnt:>2}, зайнятий {busy:>2} з {Tp} тактів ({100 * busy / Tp:5.1f}%)")
    if png:
        if save_gantt(blocks, ops, Tp, png):
            out(f"   Діаграму збережено у {png}")
    return dict(Tp_alt=Tp_alt, Tp=Tp, T1=T1, Tcp=Tcp, K=K, E=E, h=h, n=n, ops=ops, blocks=blocks, tree=tree)


TESTS = [
    ("М1", "a+b+c+d+e+f+g+h"),
    ("М2", "a-b-c-d-e-f-g-h"),
    ("М3", "a/b/c/d/e/f/g/h"),
    ("М4", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j"),
    ("P2", "a-((b-c-d)-(e-f)-g)-h"),
    ("Пам'ятка", "a+b*c + k - x - d - e - f/g/h/q"),
    ("Рис. 1", "(A+B)+C/D+G+(K/L+M+N)"),
    ("Д", "a*b*c*d + e*f*g*h + k/l - m/n"),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = print = console_out(color_enabled(args))
    args = [a for a in args if a != "--no-color"]
    units, times, png = dict(UNITS), dict(TIMES), None
    if "--units" in args:
        i = args.index("--units"); units.update(parse_kv(args[i + 1])); del args[i:i + 2]
    if "--times" in args:
        i = args.index("--times"); times.update(parse_kv(args[i + 1])); del args[i:i + 2]
    if "--png" in args:
        i = args.index("--png"); png = args[i + 1]; del args[i:i + 2]
    pipeline = "--no-pipeline" not in args
    simp = "--no-simplify" not in args
    args = [a for a in args if a not in ("--", "--no-pipeline", "--no-simplify")]
    if args and args[0] == "--tests":
        for name, e in TESTS:
            print("=" * 78); print(f"Тест {name}"); print("=" * 78)
            process(e, units, times, pipeline, simp, show_tree=False, out=out)
            print()
        return
    if args:
        process(" ".join(args), units, times, pipeline, simp, png, out=out)
        return
    print("Модель векторної системи (ЛР5, ПЗКС). Порожній рядок — вихід.")
    while True:
        try:
            e = input("\n> ")
        except EOFError:
            break
        if not e.strip():
            break
        process(e, units, times, pipeline, simp, out=out)


if __name__ == "__main__":
    main()
