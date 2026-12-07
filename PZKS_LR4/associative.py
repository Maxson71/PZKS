# -*- coding: utf-8 -*-
"""
ПЗКС, лабораторна робота №4.
Отримання множини еквівалентних форм арифметичного виразу з використанням
АСОЦІАТИВНОГО закону у вигляді винесення спільного множника за дужки:
        a*b + a*c  ->  a*(b + c),        a/d - b/d  ->  (a - b)/d

Алгоритм:
  1) вираз перевіряється (ЛР1), дужки з + та - розкриваються (ЛР2);
  2) кожна сума — список доданків, кожен доданок — список множників
     (з ознакою ділення). Спільним множником суми є множник (змінна,
     константа, функція або вираз у дужках), що входить щонайменше у два
     доданки з однаковою ознакою (множення або ділення);
  3) один крок перетворення — винесення одного спільного множника з усіх
     доданків, що його містять. Крок можна застосувати до будь-якої суми
     виразу, в тому числі до суми, що утворилася в дужках після попереднього
     кроку;
  4) усі форми отримуються обходом у ширину (граф перетворень): вершини —
     різні форми, ребра — винесення множника. Однакові форми (з точністю до
     порядку доданків і множників) об'єднуються;
  5) для кожної форми будується дерево паралельної форми (алгоритм ЛР2),
     визначаються висота і кількість операцій; обирається оптимальна форма.

Запуск:
    python associative.py "вираз"                аналіз виразу
    python associative.py "вираз" -n 50          показати до 50 форм
    python associative.py "вираз" --graph g.png  рисунок графа перетворень (Graphviz)
    python associative.py --tests                тести A1–A7 з пам'ятки
"""
import shutil
import subprocess
import sys
from collections import deque

from analyzer import analyze, render as render_lab1, color_enabled, console_out
from parallel_tree import (SyntaxParser, Node, normalize, simplify, make_sum, make_prod, build, stats,
                           tree_str, draw_ascii, draw_table, save_png, check_equivalence,
                           to_str, fmt)

MAX_FORMS = 100000         # обмеження кількості форм у графі


# ===========================================================================
#                     Канонічний запис (для порівняння форм)
# ===========================================================================

def canon(n):
    """Рядок, однаковий для форм, що відрізняються лише порядком доданків/множників."""
    k = n.kind
    if k == "num":
        return fmt(n.value)
    if k == "var":
        return n.value
    if k == "func":
        return f"{n.value}({','.join(canon(a) for a in n.items)})"
    if k == "sum":
        return "S(" + ",".join(sorted(("-" if f else "+") + canon(t) for f, t in n.items)) + ")"
    if k == "prod":
        return "P(" + ",".join(sorted(("/" if f else "*") + canon(t) for f, t in n.items)) + ")"
    raise AssertionError(k)


def factors_of(t):
    """Доданок -> список множників [(ділення?, вузол)]."""
    return list(t.items) if t.kind == "prod" else [(False, t)]


def show_factor(inv, f):
    s = to_str(f)
    if f.kind in ("sum", "prod"):
        s = f"({s})"
    return ("/" if inv else "") + s


# ===========================================================================
#                       Винесення множника за дужки
# ===========================================================================

def common_factors(s):
    """Сума -> {(ділення?, канон): [індекси доданків]} для множників,
    що є щонайменше у двох доданках."""
    occ = {}
    for i, (_, t) in enumerate(s.items):
        seen = set()
        for inv, f in factors_of(t):
            if f.kind == "num" and f.value == 1:
                continue
            key = (inv, canon(f))
            if key in seen:
                continue
            seen.add(key)
            occ.setdefault(key, []).append(i)
    return {k: v for k, v in occ.items() if len(v) >= 2}


def factor_out(s, key, idxs):
    """Виносить множник key з доданків idxs суми s. Повертає (нова сума, множник)."""
    inner, fnode = [], None
    for i in idxs:
        neg, t = s.items[i]
        rest, removed = [], False
        for inv, f in factors_of(t):
            if not removed and (inv, canon(f)) == key:
                removed, fnode = True, f
                continue
            rest.append((inv, f))
        if not rest:
            rest_node = Node("num", value=1.0)
        elif len(rest) == 1 and not rest[0][0]:
            rest_node = rest[0][1]
        else:
            rest_node = Node("prod", items=rest)
        inner.append((neg, rest_node))
    outer_neg = False
    if inner[0][0]:                              # -a*b - a*c -> -a*(b + c)
        inner = [(not ng, x) for ng, x in inner]
        outer_neg = True
    bracket = make_sum(inner, (0, 0))
    inv = key[0]
    term = make_prod([(False, bracket), (True, fnode)] if inv else [(False, fnode), (False, bracket)], (0, 0))
    new_items = []
    for i, it in enumerate(s.items):
        if i == idxs[0]:
            new_items.append((outer_neg, term))
        elif i not in idxs:
            new_items.append(it)
    return make_sum(new_items, s.span), show_factor(inv, fnode)


def transitions(n):
    """Усі вирази, отримані з n одним винесенням множника (у будь-якій сумі)."""
    k = n.kind
    if k in ("num", "var"):
        return
    if k == "sum":
        for key, idxs in common_factors(n).items():
            yield factor_out(n, key, idxs)
    if k == "func":
        for i, a in enumerate(n.items):
            for a2, lab in transitions(a):
                items = list(n.items)
                items[i] = a2
                yield Node("func", value=n.value, items=items, span=n.span), lab
        return
    for i, (fl, c) in enumerate(n.items):
        for c2, lab in transitions(c):
            items = list(n.items)
            items[i] = (fl, c2)
            yield (make_sum(items, n.span) if k == "sum" else make_prod(items, n.span)), lab


# ===========================================================================
#                         Граф форм (обхід у ширину)
# ===========================================================================

class Form:
    def __init__(self, idx, node, parent, label, depth):
        self.idx, self.node, self.parent, self.label, self.depth = idx, node, parent, label, depth
        self.tree = build(node)
        self.h, self.ops, tiers = stats(self.tree)
        self.width = max(tiers, default=0)

    def path(self, forms):
        labs, f = [], self
        while f.parent is not None:
            labs.append(f.label)
            f = forms[f.parent]
        return list(reversed(labs))


def form_graph(norm):
    forms = [Form(0, norm, None, None, 0)]
    index = {canon(norm): 0}
    edges = []
    q = deque([0])
    truncated = False
    while q:
        i = q.popleft()
        for node, lab in transitions(forms[i].node):
            key = canon(node)
            if key in index:
                j = index[key]
                if (i, j, lab) not in edges and j != i:
                    edges.append((i, j, lab))
                continue
            if len(forms) >= MAX_FORMS:
                truncated = True
                continue
            j = len(forms)
            index[key] = j
            forms.append(Form(j, node, i, lab, forms[i].depth + 1))
            edges.append((i, j, lab))
            q.append(j)
    return forms, edges, truncated


def pareto_set(forms):
    """Форми, для яких немає іншої форми з не більшою висотою і не більшою
    кількістю операцій (і хоча б одним строго меншим показником)."""
    best_by = {}
    for f in forms:
        k = (f.h, f.ops)
        if k not in best_by or f.idx < best_by[k].idx:
            best_by[k] = f
    res = []
    for (h, o), f in sorted(best_by.items()):
        if not any((h2 <= h and o2 <= o) and (h2, o2) != (h, o) for h2, o2 in best_by):
            res.append(f)
    return res


def code(form, forms):
    """Код перетворення як у пам'ятці: кількість кроків + A<множник> для кожного кроку."""
    p = form.path(forms)
    return f"{len(p)}" + "".join("A" + x for x in p) if p else "вихідна"


def graph_png(forms, edges, path, max_nodes=80):
    if not shutil.which("dot"):
        print("  (Graphviz не встановлено — граф не побудовано)")
        return False
    best = min(forms, key=lambda f: (f.h, f.ops))
    rank = "LR" if min(len(forms), max_nodes) > 20 else "TB"
    L = ['digraph G {', f' rankdir={rank}; nodesep=0.3; ranksep=0.5;',
         ' node [shape=ellipse, style=filled, fillcolor="#e3ecf7", color="#3b5b92", fontname="DejaVu Sans", fontsize=11];',
         ' edge [fontname="DejaVu Sans", fontsize=10, color="#555555", arrowsize=0.6];']
    shown = {f.idx for f in forms[:max_nodes]}
    for f in forms[:max_nodes]:
        if f.idx == 0:
            lab = to_str(f.node).replace('"', "'")
            L.append(f' n0 [shape=box, style="rounded,filled", fillcolor="#cfe0f5", label="{lab}"];')
        else:
            fill = "#c8e6c9" if f is best else "#e3ecf7"
            L.append(f' n{f.idx} [label="{f.idx}\\nH={f.h}, {f.ops} оп.", fillcolor="{fill}"];')
    for i, j, lab in edges:
        if i in shown and j in shown:
            L.append(f' n{i} -> n{j} [label="A{lab}"];')
    L.append("}")
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", path], input="\n".join(L).encode("utf-8"), check=True)
    return True


# ===========================================================================
#                                   ВИВЕДЕННЯ
# ===========================================================================

def process(expr, limit=25, graph=None, png_prefix=None, out=print, simplify_on=True):
    out(f"Вираз: {expr}")
    tokens, errors, _ = analyze(expr)
    if errors:
        out("Вираз містить помилки (ЛР1):")
        out(render_lab1(expr, errors, color=False))
        return None
    ast = SyntaxParser(tokens).parse()
    norm = normalize(ast)
    out(f"\n1) Вихідна форма (після розкриття дужок з + та -):\n   {to_str(norm)}")
    if simplify_on:
        errs = []
        simp = simplify(norm, errs)
        if errs:
            out("   Вираз містить ділення на нуль (див. ЛР2) — перетворення не виконуються.")
            return None
        if to_str(simp) != to_str(norm):
            norm = simp
            out(f"   Після спрощення (ЛР2): {to_str(norm)}")
    forms, edges, truncated = form_graph(norm)
    f0 = forms[0]
    out(f"   Дерево паралельної форми: висота {f0.h}, операцій {f0.ops}")

    out(f"\n2) Граф перетворень: {len(forms)} форм, {len(edges)} переходів"
        + (f" (обмежено {MAX_FORMS} формами)" if truncated else ""))
    if len(forms) == 1:
        out("   Спільних множників немає — вираз не можна перетворити винесенням за дужки.")
    by_depth = {}
    for f in forms:
        by_depth[f.depth] = by_depth.get(f.depth, 0) + 1
    out("   Кількість форм за кількістю кроків: " + ", ".join(f"{d}: {c}" for d, c in sorted(by_depth.items())))

    best = min(forms, key=lambda f: (f.h, f.ops, f.idx))
    fewest = min(forms, key=lambda f: (f.ops, f.h, f.idx))
    out(f"\n3) Множина еквівалентних форм (показано {min(limit, len(forms))} з {len(forms)}):")
    out(f"   {'№':>4}  {'H':>2} {'оп.':>4}  форма  ::: код перетворення")
    listing = forms[:limit]
    if best not in listing:
        listing = listing[:-1] + [best]
    for f in listing:
        mark = "  <- оптимальна" if f is best else ""
        out(f"   {f.idx:>4}  {f.h:>2} {f.ops:>4}  {to_str(f.node)}  ::: {code(f, forms)}{mark}")

    out(f"\n4) Оптимальна форма (мінімальна висота, потім мінімум операцій) — №{best.idx}:")
    out(f"   {to_str(best.node)}   ::: {code(best, forms)}")
    out(f"   Дерево паралельної форми:\n   {tree_str(best.tree)}\n")
    out(draw_ascii(best.tree))
    out(f"\n   Висота: {f0.h} -> {best.h};  операцій: {f0.ops} -> {best.ops};  ширина: {best.width}")
    if fewest is not best:
        out(f"   Форма з найменшою кількістю операцій — №{fewest.idx}: {to_str(fewest.node)} "
            f"(висота {fewest.h}, операцій {fewest.ops})")

    pareto = pareto_set(forms)
    out(f"\n   Парето-оптимальні форми (жодна інша форма не краща одночасно за висотою "
        f"і кількістю операцій):")
    for f in pareto:
        out(f"   №{f.idx:<5} H={f.h}, операцій {f.ops}:  {to_str(f.node)}")

    bad = [f.idx for f in forms if not check_equivalence(ast, f.tree, trials=5)[0]]
    out(f"\n5) Перевірка еквівалентності всіх {len(forms)} форм вихідному виразу: "
        + ("OK" if not bad else f"ПОМИЛКА у формах {bad}"))
    if graph:
        if graph_png(forms, edges, graph):
            out(f"   Граф перетворень збережено у {graph}")
    if png_prefix:
        save_png(f0.tree, png_prefix + "_orig.png")
        save_png(best.tree, png_prefix + "_best.png")
    return forms, edges


TESTS = [
    ("Пам'ятка", "a*k - c*k + b*t - c*t - a*x + t*x"),
    ("A1", "a*b+a*c+b*c"),
    ("A2", "a*(b-2)+c*(b-2)"),
    ("A3", "a*b-2*a+b*c-c*2"),
    ("A4", "a/b-c/b+2/b"),
    ("A5", "a/(b-1)-c/(b-1)+2/(b-1)-t"),
    ("A6", "a-b*k+b*t-f*f*5.9+f*q+g*f*5.9-g*q-f/(d+q-w)-g/(d+q-w)"),
    ("A7", "a-b*k+b*t-b*f*f*5.9+b*f*q+b*g*f*5.9-b*g*q-b*w/p+b*y*m/p-b*y/p-x*x/(d+q-w)"
           "+3*x/(d+q-w)+3*x/(d+q-w)+3*3/(d+q-w)"),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = print = console_out(color_enabled(args))
    args = [a for a in args if a != "--no-color"]
    limit, graph = 25, None
    if "-n" in args:
        i = args.index("-n"); limit = int(args[i + 1]); del args[i:i + 2]
    if "--graph" in args:
        i = args.index("--graph"); graph = args[i + 1]; del args[i:i + 2]
    simp = "--no-simplify" not in args
    args = [a for a in args if a not in ("--", "--no-simplify")]
    if args and args[0] == "--tests":
        for name, e in TESTS:
            print("=" * 78); print(f"Тест {name}"); print("=" * 78)
            process(e, limit, simplify_on=simp, out=out)
            print()
        return
    if args:
        process(" ".join(args), limit, graph, simplify_on=simp, out=out)
        return
    print("Винесення спільних множників за дужки (ЛР4, ПЗКС). Порожній рядок — вихід.")
    while True:
        try:
            e = input("\n> ")
        except EOFError:
            break
        if not e.strip():
            break
        process(e, limit, simplify_on=simp, out=out)


if __name__ == "__main__":
    main()
