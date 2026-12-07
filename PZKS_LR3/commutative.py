# -*- coding: utf-8 -*-
"""
ПЗКС, лабораторна робота №3.
Отримання множини еквівалентних форм арифметичного виразу
з використанням КОМУТАТИВНОГО закону (a + b = b + a, a * b = b * a).

Ідея. Дерево паралельної форми для заданого запису виразу будується без
перестановок: об'єднувати (групувати) можна лише СУСІДНІ доданки/множники
(асоціативність). Комутативний закон дозволяє переставляти доданки в сумах і
множники в добутках; різні перестановки дають різні форми виразу з різною
висотою дерева. Програма:
  1) перевіряє вираз (ЛР1) і розкриває дужки з + та - (ЛР2);
  2) для кожної суми/добутку перебирає перестановки елементів
     (до 8 елементів — повний перебір, більше — випадкова вибірка);
  3) для кожної перестановки будує дерево мінімальної висоти, що зберігає
     порядок елементів (динамічне програмування по відрізках);
  4) виводить множину отриманих форм, розподіл висот та оптимальну форму.

Запуск:
    python commutative.py "вираз"          аналіз виразу
    python commutative.py "вираз" -n 30    показати 30 форм (за замовчуванням 15)
    python commutative.py --tests          тести K1–K5 з пам'ятки
"""
import itertools
import math
import random
import sys
from collections import Counter
from functools import lru_cache

from analyzer import analyze, render as render_lab1, color_enabled, console_out
from parallel_tree import (SyntaxParser, Node, normalize, T, leaf, stats, tree_str,
                           draw_ascii, draw_table, save_png, check_equivalence, to_str)

FULL_PERM_LIMIT = 8        # до скількох елементів перебирати всі перестановки
SAMPLE_SIZE = 20000        # розмір випадкової вибірки для довших сум/добутків


# ===========================================================================
#   Дерево мінімальної висоти, що ЗБЕРІГАЄ порядок елементів (асоціативність)
# ===========================================================================
#
# Елементи суми — доданки зі знаком, добутку — множники з ознакою ділення.
# Відрізок елементів [i..j] обчислюється деревом, яке дає або значення
# відрізка (прапорець False), або протилежне/обернене значення (True) —
# прапорець завжди дорівнює прапорцю першого елемента відрізка.
# Об'єднання двох сусідніх відрізків L і R:
#     сума:    прапорці однакові -> L + R,  різні -> L - R
#     добуток: прапорці однакові -> L * R,  різні -> L / R
# Висота: H[i][j] = min по k ( max(H[i][k], H[k+1][j]) ) + 1.


def unary(t, kind):
    return T("-", [t], "neg") if kind == "sum" else T("/", [leaf("1"), t], "/")


def _dp(heights):
    n = len(heights)
    H = [[0] * n for _ in range(n)]
    K = [[0] * n for _ in range(n)]
    for i in range(n):
        H[i][i] = heights[i]
    for length in range(2, n + 1):
        for i in range(0, n - length + 1):
            j = i + length - 1
            best, bk = None, None
            for k in range(i, j):
                h = max(H[i][k], H[k + 1][j]) + 1
                # при рівній висоті — найбільш збалансований поділ
                key = (h, abs((k - i + 1) - (j - k)))
                if best is None or key < best:
                    best, bk = key, k
            H[i][j], K[i][j] = best[0], bk
    return H, K


@lru_cache(maxsize=None)
def ordered_height(seq):
    """seq = ((прапорець, висота), ...) -> мінімальна висота з збереженням порядку."""
    hs = [h for _, h in seq]
    H, _ = _dp(hs)
    a = H[0][len(hs) - 1] + (1 if seq[0][0] else 0)          # унарна операція над коренем
    if not seq[0][0]:
        return a
    H2, _ = _dp([hs[0] + 1] + hs[1:])                       # унарна над першим елементом
    return min(a, H2[0][len(hs) - 1])


def balance_ordered(elems, kind):
    """elems = [(прапорець, T)] у заданому порядку -> T мінімальної висоти."""
    def build_dp(el):
        H, K = _dp([t.height for _, t in el])

        def rec(i, j):
            if i == j:
                return el[i][0], el[i][1]
            k = K[i][j]
            fl, l = rec(i, k)
            fr, r = rec(k + 1, j)
            if kind == "sum":
                op = "+" if fl == fr else "-"
            else:
                op = "*" if fl == fr else "/"
            return fl, T(op, [l, r], op)
        return rec(0, len(el) - 1)

    flag, a = build_dp(elems)
    if flag:
        a = unary(a, kind)
        first = (False, unary(elems[0][1], kind))
        _, b = build_dp([first] + elems[1:])
        if b.height <= a.height:
            return b
    return a


def build_ordered(n):
    """Нормалізований вираз -> дерево паралельної форми без перестановок."""
    k = n.kind
    if k == "num":
        from parallel_tree import fmt
        return leaf(fmt(n.value))
    if k == "var":
        return leaf(n.value)
    if k == "func":
        return T(n.value + ("()" if not n.items else ""), [build_ordered(a) for a in n.items], "func")
    return balance_ordered([(f, build_ordered(c)) for f, c in n.items], k)


# ===========================================================================
#                 Перестановки (комутативний закон)
# ===========================================================================

def with_items(n, items):
    return Node(n.kind, value=n.value, items=items, op=n.op, span=n.span)


def node_height(n):
    return build_ordered(n).height


def valid_order(items, kind):
    """Добуток не починаємо з дільника, якщо є хоча б один множник без ділення
    (інакше запис матиме вигляд 1/b*a)."""
    if kind == "prod" and items[0][0] and not all(f for f, _ in items):
        return False
    return True


def greedy_order(elems):
    """Порядок елементів, отриманий жадібним об'єднанням (як у ЛР2):
    послідовність листів жадібного дерева — кандидат на оптимальну перестановку."""
    import heapq
    heap = [(h, i, f, [i]) for i, (f, h) in enumerate(elems)]
    heapq.heapify(heap)
    while len(heap) > 1:
        h1, i1, f1, s1 = heapq.heappop(heap)
        h2, i2, f2, s2 = heapq.heappop(heap)
        if i2 < i1:
            h1, i1, f1, s1, h2, i2, f2, s2 = h2, i2, f2, s2, h1, i1, f1, s1
        if f1 and not f2:
            seq, flag = s2 + s1, False                 # додатний елемент — першим
        else:
            seq, flag = s1 + s2, f1 and f2
        heapq.heappush(heap, (max(h1, h2) + 1, i1, flag, seq))
    return heap[0][3]


def candidate_orders(n_items, kind, rng):
    """Перестановки індексів 0..n-1: повний перебір або випадкова вибірка."""
    n = len(n_items)
    if n <= FULL_PERM_LIMIT:
        yield from itertools.permutations(range(n))
        return
    idx = list(range(n))
    yield tuple(idx)
    for _ in range(SAMPLE_SIZE):
        rng.shuffle(idx)
        yield tuple(idx)


def item_key(flag, node, kind):
    sign = ("-" if flag else "+") if kind == "sum" else ("/" if flag else "*")
    return sign + to_str(node)


class FormSet:
    """Результат аналізу одного вузла-суми/добутку."""

    def __init__(self):
        self.hist = Counter()          # висота -> кількість перестановок
        self.total = 0                 # кількість різних перестановок (перевірених)
        self.full = True               # повний перебір чи вибірка


def best_form(n, rng):
    """Оптимальна форма вузла (рекурсивно): найкращі форми дочірніх вузлів +
    найкраща перестановка з кандидатів (жадібна, вихідна)."""
    k = n.kind
    if k in ("num", "var"):
        return n
    if k == "func":
        return with_items(n, [best_form(a, rng) for a in n.items])
    kids = [(f, best_form(c, rng)) for f, c in n.items]
    hs = [(f, node_height(c)) for f, c in kids]
    cands = [list(range(len(kids))), greedy_order(hs)]
    if all(f for f, _ in hs):                           # усі від'ємні/дільники
        g = greedy_order(hs)
        j = min(g, key=lambda i: hs[i][1])
        cands.append([j] + [i for i in g if i != j])
    best = None
    for order in cands:
        items = [kids[i] for i in order]
        if not valid_order(items, k):
            continue
        h = ordered_height(tuple(hs[i] for i in order))
        if best is None or h < best[0]:
            best = (h, items)
    return with_items(n, best[1])


def count_forms(n):
    """Загальна кількість різних записів виразу за комутативним законом."""
    k = n.kind
    if k in ("num", "var"):
        return 1
    if k == "func":
        return math.prod(count_forms(a) for a in n.items)
    keys = Counter(item_key(f, c, k) for f, c in n.items)
    m = len(n.items)
    denom = math.prod(math.factorial(v) for v in keys.values())
    if k == "prod" and not all(f for f, _ in n.items):
        # першим має стояти множник без ділення
        perms = sum(math.factorial(m - 1) * v // denom
                    for key, v in keys.items() if key[0] == "*")
    else:
        perms = math.factorial(m) // denom
    return perms * math.prod(count_forms(c) for _, c in n.items)


def enumerate_root(n, best_kids, rng):
    """Перестановки елементів кореневої суми/добутку (дочірні вузли — в
    оптимальній формі). Повертає FormSet і список (висота, форма)."""
    k = n.kind
    fs = FormSet()
    kids = best_kids
    hs = [(f, node_height(c)) for f, c in kids]
    keys = [item_key(f, c, k) for f, c in kids]
    seen, forms = set(), []
    fs.full = len(kids) <= FULL_PERM_LIMIT
    for order in candidate_orders(kids, k, rng):
        sig = tuple(keys[i] for i in order)
        if sig in seen:
            continue
        seen.add(sig)
        items = [kids[i] for i in order]
        if not valid_order(items, k):
            continue
        h = ordered_height(tuple(hs[i] for i in order))
        fs.hist[h] += 1
        fs.total += 1
        forms.append((h, order))
    return fs, forms


def sub_forms(n, rng, cap=6):
    """Кілька різних форм кожного вкладеного вузла (для різноманіття множини)."""
    k = n.kind
    if k in ("num", "var"):
        return [n]
    if k == "func":
        base = [best_form(a, rng) for a in n.items]
        out = [with_items(n, base)]
        for i, a in enumerate(n.items):
            for alt in sub_forms(a, rng, cap)[1:]:
                out.append(with_items(n, base[:i] + [alt] + base[i + 1:]))
        return out[:cap]
    b = best_form(n, rng)
    out = [b]
    if len(n.items) <= FULL_PERM_LIMIT:
        ords = itertools.permutations(range(len(b.items)))
    else:
        ords = (tuple(rng.sample(range(len(b.items)), len(b.items))) for _ in range(200))
    res = []
    seen = {to_str(b)}
    for o in ords:
        items = [b.items[i] for i in o]
        if not valid_order(items, k):
            continue
        f = with_items(b, items)
        s = to_str(f)
        if s in seen:
            continue
        seen.add(s)
        res.append((node_height(f), s, f))
    res.sort(key=lambda x: (x[0], x[1]))
    # беремо форми з різними висотами (найкращі та найгірші)
    if res:
        pick = res[:cap // 2] + res[-(cap - cap // 2 - 1):]
        out += [f for _, _, f in pick]
    return out[:cap]


def form_set(norm, rng, limit):
    """Множина форм усього виразу: перестановки кореня + варіанти вкладених вузлів."""
    if norm.kind not in ("sum", "prod"):
        b = best_form(norm, rng)
        return None, [(node_height(norm), norm)] + ([(node_height(b), b)] if to_str(b) != to_str(norm) else [])
    best_kids = [(f, best_form(c, rng)) for f, c in norm.items]
    fs, perms = enumerate_root(norm, best_kids, rng)
    forms = {}

    def add(node):
        s = to_str(node)
        if s not in forms:
            forms[s] = (node_height(node), node)

    add(norm)                                                   # вихідний запис
    perms.sort(key=lambda x: x[0])
    sel = perms[:limit] + perms[-max(3, limit // 4):]
    for h, order in sel:
        add(with_items(norm, [best_kids[i] for i in order]))
    # варіанти вкладених сум/добутків при оптимальному порядку кореня
    best_root = best_form(norm, rng)
    for i, (f, c) in enumerate(best_root.items):
        for alt in sub_forms(c, rng)[1:]:
            items = list(best_root.items)
            items[i] = (f, alt)
            add(with_items(best_root, items))
    out = sorted(forms.values(), key=lambda x: x[0])
    return fs, out


# ===========================================================================
#                                ВИВЕДЕННЯ
# ===========================================================================

def process(expr, limit=15, png_prefix=None, out=print):
    out(f"Вираз: {expr}")
    tokens, errors, _ = analyze(expr)
    if errors:
        out("Вираз містить помилки (ЛР1):")
        out(render_lab1(expr, errors, color=False))
        return None
    ast = SyntaxParser(tokens).parse()
    norm = normalize(ast)
    rng = random.Random(7)

    t0 = build_ordered(norm)
    h0, n0, tiers0 = stats(t0)
    out(f"\n1) Вихідна форма (після розкриття дужок з + та -):\n   {to_str(norm)}")
    out(f"   Дерево без перестановок: висота {h0}, операцій {n0}\n   {tree_str(t0)}")

    total = count_forms(norm)
    fs, forms = form_set(norm, rng, limit)
    out(f"\n2) Кількість форм за комутативним законом (усі перестановки доданків і "
        f"множників на всіх рівнях): {total}")
    if fs:
        mode = "повний перебір" if fs.full else f"випадкова вибірка"
        out(f"   Перестановки елементів верхнього рівня ({len(norm.items)} шт., {mode}, "
            f"перевірено {fs.total}):")
        for h in sorted(fs.hist):
            share = 100 * fs.hist[h] / fs.total
            out(f"      висота {h}: {fs.hist[h]:>7} форм ({share:5.1f}%)")

    best = best_form(norm, rng)
    tb = build_ordered(best)
    hb, nb, tiersb = stats(tb)

    out(f"\n3) Множина еквівалентних форм (показано {min(limit, len(forms))} з {len(forms)} "
        f"згенерованих; відсортовано за висотою):")
    shown = forms[:limit - 3] + [f for f in forms[-3:] if f not in forms[:limit - 3]] \
        if len(forms) > limit else forms
    src = to_str(norm)
    for i, (h, f) in enumerate(shown, 1):
        s = to_str(f)
        mark = "  <- вихідна" if s == src else ("  <- оптимальна" if s == to_str(best) else "")
        out(f"   {i:>3}. [висота {h}] {s}{mark}")

    out(f"\n4) Оптимальна форма:\n   {to_str(best)}")
    out(f"   Дерево паралельної форми:\n   {tree_str(tb)}\n")
    out(draw_ascii(tb))
    out("\n   Табличний вигляд:")
    out("\n".join("   " + l for l in draw_table(tb).split("\n")))
    out(f"\n   Висота: {h0} -> {hb};  операцій: {nb};  ширина: {max(tiersb, default=0)};  "
        f"по ярусах: " + ", ".join(f"{i + 1}: {c}" for i, c in enumerate(tiersb)))
    ok, cnt, _ = check_equivalence(ast, tb)
    out(f"\n5) Перевірка еквівалентності оптимальної форми: {'OK' if ok else 'ПОМИЛКА'} ({cnt} наборів значень)")
    if png_prefix:
        save_png(t0, png_prefix + "_orig.png")
        save_png(tb, png_prefix + "_best.png")
    return best


TESTS = [
    ("Пам'ятка", "a + b*c + d"),
    ("K1", "a-b*c+k"),
    ("K2", "A - B*c - L*k*2 + D*t/d*y - H + Q*3 - J*(w-1)/r + P"),
    ("K3", "A-B*c-J*(d*t*j-u*t+c*r-1+w-k/q+m*(n-k*s+z*(y+u*p-y/r-5)+x+t/2))/r+P"),
    ("K4", "a + b*c + d + e*f*g + h*i + j*(k + L + m*(n-p*q+r) - s*t)"),
    ("K5", "exp(sin(a+b/2-pi)+a*cos(a*pi+b*pi/3-w+k*t)-5+log(2.72)/T-1)+2048+a+b*c+log(t-1)"
           "-2*log(Q)-8*d/dt*exp(t/2+H)-sin(a)/cos(a)"),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = print = console_out(color_enabled(args))
    args = [a for a in args if a != "--no-color"]
    limit = 15
    png = None
    if "-n" in args:
        i = args.index("-n"); limit = int(args[i + 1]); del args[i:i + 2]
    if "--png" in args:
        i = args.index("--png"); png = args[i + 1]; del args[i:i + 2]
    args = [a for a in args if a != "--"]
    if args and args[0] == "--tests":
        for name, e in TESTS:
            print("=" * 78); print(f"Тест {name}"); print("=" * 78)
            process(e, limit, out=out)
            print()
        return
    if args:
        process(" ".join(args), limit, png, out=out)
        return
    print("Комутативні перетворення (ЛР3, ПЗКС). Порожній рядок — вихід.")
    while True:
        try:
            e = input("\n> ")
        except EOFError:
            break
        if not e.strip():
            break
        process(e, limit, out=out)


if __name__ == "__main__":
    main()
