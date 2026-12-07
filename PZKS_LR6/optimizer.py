# -*- coding: utf-8 -*-
"""
ПЗКС, лабораторна робота №6.
Вибір оптимального способу розпаралелювання арифметичного виразу (АВ)
для векторної системи варіанта 90 (2 блоки +/-, 1 блок *, 1 блок /).

Множина графів паралельної форми будується з результатів ЛР2–ЛР4:
  * ЛР4 (associative.py) — форми, отримані винесенням спільних множників
    за дужки (обхід графа перетворень у ширину, до --limit форм);
  * для кожної форми будуються кілька дерев паралельної форми:
        ЛР2   — дерево мінімальної висоти (жадібне балансування);
        ЛР3   — дерево оптимальної за висотою перестановки доданків/множників
                (комутативний закон) та дерева кількох інших перестановок;
        посл. — послідовне дерево (обчислення зліва направо, як записано);
        час   — дерево, збалансоване за ТРИВАЛІСТЮ операцій (а не за висотою):
                об'єднуються два елементи, що найраніше будуть обчислені;
  * однакові дерева об'єднуються.
Кожне дерево моделюється на векторній системі (vector_system.py, ЛР5):
визначаються Tp, T1, Kп = T1/Tp, E = Kп/P. Оптимальною вважається форма з
мінімальним Tp (далі — менше операцій, менша висота).

Направлений пошук: променевий пошук (beam search) у просторі форм.
Сусідні форми отримуються винесенням множника (ЛР4) і перестановкою двох
сусідніх доданків/множників (ЛР3); цільова функція — Tp, отриманий
моделюванням на заданій системі. На кожному кроці залишаються B найкращих
форм. Пошук зупиняється, якщо кілька кроків поспіль результат не
покращується або вичерпано ліміт оцінок.

Запуск:
    python optimizer.py "вираз"                    повний перебір + направлений пошук
    python optimizer.py "вираз" --limit 300 --beam 8
    python optimizer.py "вираз" -n 20              показати 20 рядків таблиці
    python optimizer.py "вираз" --csv res.csv      повна таблиця у CSV
    python optimizer.py "вираз" --times "+=1,-=1,*=2,/=4" --units "add=2,mul=1,div=1"
    python optimizer.py --tests
"""
import csv
import heapq
import random
import sys
from collections import deque

from analyzer import analyze, render as render_lab1, color_enabled, console_out
from parallel_tree import (SyntaxParser, Node, normalize, simplify, build, stats, tree_str,
                           T, leaf, to_str, fmt, check_equivalence, const_value, draw_ascii)
import commutative as L3
import associative as L4
import vector_system as L5

UNITS = dict(L5.UNITS)
TIMES = dict(L5.TIMES)


# ===========================================================================
#                 Варіанти дерев для однієї форми виразу
# ===========================================================================

def op_dur(op, times):
    return L5.op_time(op, times)


def build_timed(n, times):
    """Дерево, збалансоване за тривалістю: замість висоти використовується
    час готовності піддерева (довжина критичного шляху в тактах)."""
    k = n.kind
    if k == "num":
        t = leaf(fmt(n.value)); t.ready = 0; return t
    if k == "var":
        t = leaf(n.value); t.ready = 0; return t
    if k == "func":
        ch = [build_timed(a, times) for a in n.items]
        t = T(n.value + ("()" if not ch else ""), ch, "func")
        t.ready = max((c.ready for c in ch), default=0) + op_dur("func", times)
        return t
    items = [(f, build_timed(c, times)) for f, c in n.items]

    def mk(label, ch, op):
        t = T(label, ch, op)
        t.ready = max(c.ready for c in ch) + op_dur(op, times)
        return t

    heap = [(t.ready, i, f, t) for i, (f, t) in enumerate(items)]
    heapq.heapify(heap)
    while len(heap) > 1:
        r1, i1, f1, a = heapq.heappop(heap)
        r2, i2, f2, b = heapq.heappop(heap)
        if i2 < i1:
            f1, a, f2, b, i1, i2 = f2, b, f1, a, i2, i1
        if k == "sum":
            if f1 == f2:   node, flag = mk("+", [a, b], "+"), f1
            elif not f1:   node, flag = mk("-", [a, b], "-"), False
            else:          node, flag = mk("-", [b, a], "-"), False
        else:
            if f1 == f2:   node, flag = mk("*", [a, b], "*"), f1
            elif not f1:   node, flag = mk("/", [a, b], "/"), False
            else:          node, flag = mk("/", [b, a], "/"), False
        heapq.heappush(heap, (node.ready, i1, flag, node))
    _, _, flag, t = heap[0]
    if flag:
        if k == "sum":
            t = mk("-", [t], "neg")
        else:
            one = leaf("1"); one.ready = 0
            t = mk("/", [one, t], "/")
    return t


def build_sequential(n):
    """Послідовне дерево: елементи сум і добутків об'єднуються зліва направо."""
    k = n.kind
    if k == "num":
        return leaf(fmt(n.value))
    if k == "var":
        return leaf(n.value)
    if k == "func":
        return T(n.value + ("()" if not n.items else ""), [build_sequential(a) for a in n.items], "func")
    items = [(f, build_sequential(c)) for f, c in n.items]
    f0, acc = items[0]
    if f0:
        acc = L3.unary(acc, k)
    for f, t in items[1:]:
        op = ("-" if f else "+") if k == "sum" else ("/" if f else "*")
        acc = T(op, [acc, t], op)
    return acc


def tree_variants(form, rng, perms=4):
    """Дерева паралельної форми для форми виразу: (мітка, дерево)."""
    out = [("ЛР2", build(form)),
           ("час", build_timed(form, TIMES)),
           ("ЛР3", L3.build_ordered(L3.best_form(form, rng))),
           ("посл.", build_sequential(form))]
    if perms and form.kind in ("sum", "prod") and len(form.items) > 1:
        _, fs = L3.form_set(form, rng, perms)
        for _, f in fs[:perms]:
            out.append(("ЛР3*", L3.build_ordered(f)))
    return out


# ===========================================================================
#                           Оцінка дерева на системі
# ===========================================================================

class Result:
    def __init__(self, form, form_code, src, tree, units, times):
        self.form, self.code, self.src, self.tree = form, form_code, src, tree
        self.h, self.n, _ = stats(tree)
        ops = L5.collect_ops(tree, times)
        self.Tp, self.blocks, _ = L5.simulate(ops, units, times, True)
        self.ops = ops
        self.T1 = sum(o.time for o in ops)
        self.P = sum(units.values())
        self.K = self.T1 / self.Tp if self.Tp else 0
        self.E = self.K / self.P
        self.mul = sum(1 for o in ops if o.type == "mul")
        self.div = sum(1 for o in ops if o.type == "div")
        self.add = sum(1 for o in ops if o.type == "add")

    def key(self):
        return (self.Tp, self.n, self.h, tree_str(self.tree))


_cache = {}


def evaluate(form, form_code, rng, units, times, perms=4):
    """Усі варіанти дерев для форми -> список Result (без дублікатів дерев)."""
    res = []
    for src, t in tree_variants(form, rng, perms):
        s = tree_str(t)
        if s in _cache:
            r = _cache[s]
            if r not in res:
                res.append(r)
            continue
        r = Result(form, form_code, src, t, units, times)
        _cache[s] = r
        res.append(r)
    return res


# ===========================================================================
#                 Повний перебір (обмежений) множини форм
# ===========================================================================

def all_forms(norm, limit):
    """Обхід у ширину графа перетворень ЛР4. Повертає [(форма, код)]."""
    forms = [(norm, "вихідна")]
    seen = {L4.canon(norm)}
    q = deque([(norm, [])])
    truncated = False
    while q:
        n, path = q.popleft()
        for n2, lab in L4.transitions(n):
            key = L4.canon(n2)
            if key in seen:
                continue
            if len(forms) >= limit:
                truncated = True
                continue
            seen.add(key)
            p2 = path + [lab]
            forms.append((n2, f"{len(p2)}" + "".join("A" + x for x in p2)))
            q.append((n2, p2))
    return forms, truncated


def exhaustive(norm, limit, units, times):
    rng = random.Random(5)
    forms, truncated = all_forms(norm, limit)
    results, seen = [], set()
    for f, c in forms:
        for r in evaluate(f, c, rng, units, times, perms=4 if len(forms) <= 60 else 2):
            s = tree_str(r.tree)
            if s not in seen:
                seen.add(s)
                if r.code != c and r.form is not f:
                    # те саме дерево отримано з іншої форми — залишаємо першу
                    pass
                results.append(r)
    results.sort(key=lambda r: r.key())
    return forms, truncated, results


# ===========================================================================
#                           Направлений пошук
# ===========================================================================

def swaps(n):
    """Форми, отримані перестановкою двох сусідніх елементів будь-якої суми/добутку."""
    k = n.kind
    if k in ("num", "var"):
        return
    if k == "func":
        for i, a in enumerate(n.items):
            for a2 in swaps(a):
                items = list(n.items); items[i] = a2
                yield Node("func", value=n.value, items=items, span=n.span)
        return
    for i in range(len(n.items) - 1):
        items = list(n.items)
        items[i], items[i + 1] = items[i + 1], items[i]
        if L3.valid_order(items, k):
            yield L3.with_items(n, items)
    for i, (f, c) in enumerate(n.items):
        for c2 in swaps(c):
            items = list(n.items); items[i] = (f, c2)
            yield L3.with_items(n, items)


def form_score(form, units, times):
    """Цільова функція направленого пошуку: найкращий Tp серед швидких варіантів дерева
    (ЛР2, час, порядок запису)."""
    best = None
    for src, t in (("ЛР2", build(form)), ("час", build_timed(form, times)),
                   ("ЛР3", L3.build_ordered(form)), ("посл.", build_sequential(form))):
        s = tree_str(t)
        r = _cache.get(s)
        if r is None:
            r = Result(form, "", src, t, units, times)
            _cache[s] = r
        if best is None or r.key() < best.key():
            best = r
    return best


def beam_search(norm, units, times, beam=8, max_evals=400, patience=3):
    start = form_score(norm, units, times)
    frontier = [(start, norm, "вихідна")]
    seen = {to_str(norm)}
    best = (start, norm, "вихідна")
    evals, steps, stall = 1, [], 0
    steps.append((0, start.Tp, start.n, to_str(norm)))
    it = 0
    while frontier and evals < max_evals and stall < patience:
        it += 1
        cand = []
        for r, f, code in frontier:
            neigh = [(f2, code + " A" + lab) for f2, lab in L4.transitions(f)]
            neigh += [(f2, code + " П") for f2 in swaps(f)]
            for f2, c2 in neigh:
                s = to_str(f2)
                if s in seen:
                    continue
                seen.add(s)
                r2 = form_score(f2, units, times)
                evals += 1
                cand.append((r2, f2, c2))
                if evals >= max_evals:
                    break
            if evals >= max_evals:
                break
        if not cand:
            break
        cand.sort(key=lambda x: x[0].key())
        frontier = cand[:beam]
        if frontier[0][0].key()[:3] < best[0].key()[:3]:
            best, stall = frontier[0], 0
        else:
            stall += 1
        steps.append((it, frontier[0][0].Tp, frontier[0][0].n, to_str(frontier[0][1])))
    return best, evals, steps


# ===========================================================================
#                                  Виведення
# ===========================================================================

def short(s, w=58):
    return s if len(s) <= w else s[:w - 1] + "…"


def process(expr, limit=300, beam=8, n_show=15, csv_path=None, png=None,
            units=UNITS, times=TIMES, out=print):
    _cache.clear()
    out(f"Вираз: {expr}")
    tokens, errors, _ = analyze(expr)
    if errors:
        out("Вираз містить помилки (ЛР1):")
        out(render_lab1(expr, errors, color=False))
        return None
    ast = SyntaxParser(tokens).parse()
    norm = normalize(ast)
    errs = []
    s = simplify(norm, errs)
    if errs:
        out("Ділення на нуль (ЛР2) — моделювання неможливе.")
        return None
    if const_value(s) is None:
        norm = s
    P = sum(units.values())
    out(f"\n1) Система (ЛР5, варіант 90): блоки +/-: {units['add']}, *: {units['mul']}, "
        f"/: {units['div']} (P = {P}); тривалості: +,- = {times['+']}, * = {times['*']}, "
        f"/ = {times['/']} такти; конвеєрні блоки")

    forms, truncated, results = exhaustive(norm, limit, units, times)
    rng = random.Random(5)
    base = Result(norm, "вихідна", "посл.", build_sequential(norm), units, times)
    out(f"\n2) Множина графів паралельної форми:")
    out(f"   форм виразу (ЛР4, винесення за дужки): {len(forms)}"
        + (f" (досягнуто ліміту {limit})" if truncated else " (повний граф)"))
    out(f"   різних дерев (варіанти ЛР2/ЛР3/час/посл. для кожної форми): {len(results)}")

    best = results[0]
    opt = [r for r in results if r.Tp == best.Tp]
    worst = results[-1]
    out(f"\n3) Результати моделювання (відсортовано за Tp; показано {min(n_show, len(results))} "
        f"з {len(results)}):")
    hdr = f"   {'№':>4} {'Tp':>3} {'T1':>3} {'Kп':>6} {'E':>6} {'оп.':>4} {'H':>2} {'*':>2} {'/':>2}  {'дерево':<10}{'форма':<9} граф"
    out(hdr)
    rows = results[:n_show - 2] + ([None] if len(results) > n_show else []) + results[-2:] \
        if len(results) > n_show else results
    for r in rows:
        if r is None:
            out("    ...")
            continue
        i = results.index(r) + 1
        out(f"   {i:>4} {r.Tp:>3} {r.T1:>3} {r.K:>6.3f} {r.E:>6.3f} {r.n:>4} {r.h:>2} {r.mul:>2} {r.div:>2}  "
            f"{r.src:<10}{short(r.code, 8):<9} {short(tree_str(r.tree), 52)}")

    out(f"\n   Вихідний вираз, послідовне дерево: Tp = {base.Tp}, Kп = {base.K:.3f}")
    out(f"   Найгірше дерево множини: Tp = {worst.Tp};  найкраще: Tp = {best.Tp}")
    out(f"   Оптимальних графів (Tp = {best.Tp}): {len(opt)}")

    out(f"\n4) Оптимальна форма: {to_str(best.form)}   ::: {best.code}, дерево «{best.src}»")
    out(f"   Граф: {tree_str(best.tree)}")
    out(f"   Tp = {L5.tacts(best.Tp)}, T1 = {L5.tacts(best.T1)}, Kп = {best.K:.3f}, E = {best.E:.3f}, "
        f"операцій {best.n} (+/-: {best.add}, *: {best.mul}, /: {best.div}), висота {best.h}")
    out("")
    out(draw_ascii(best.tree))
    out("\n   Часова діаграма виконання оптимального графа:")
    out("\n".join("   " + l for l in L5.diagram(best.blocks, best.ops, best.Tp).split("\n")))
    ok = check_equivalence(ast, best.tree)[0]
    out(f"   Перевірка еквівалентності вихідному виразу: {'OK' if ok else 'ПОМИЛКА'}")

    bs, evals, steps = beam_search(norm, units, times, beam=beam, max_evals=limit)
    out(f"\n5) Направлений пошук (промінь B = {beam}, ліміт {limit} оцінок): оцінено {evals} форм")
    for it, tp, nops, f in steps:
        out(f"   крок {it:>2}: найкращий Tp = {tp:>2}, операцій {nops:>2}   {short(f, 60)}")
    r = bs[0]
    out(f"   Результат: Tp = {r.Tp}, операцій {r.n}: {tree_str(r.tree)}")
    verdict = ("результати збігаються" if r.Tp == best.Tp else
               "направлений пошук знайшов кращу форму" if r.Tp < best.Tp else
               "направлений пошук не досяг оптимуму перебору")
    out(f"   Порівняння: направлений пошук Tp = {r.Tp} ({evals} оцінок), перебір Tp = {best.Tp} "
        f"({len(results)} дерев) — {verdict}.")

    if csv_path:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["№", "Tp", "T1", "Kп", "E", "операцій", "висота", "+/-", "*", "/",
                        "дерево", "код форми", "форма", "граф"])
            for i, x in enumerate(results, 1):
                w.writerow([i, x.Tp, x.T1, f"{x.K:.3f}", f"{x.E:.3f}", x.n, x.h, x.add, x.mul, x.div,
                            x.src, x.code, to_str(x.form), tree_str(x.tree)])
        out(f"\n   Повну таблицю збережено у {csv_path}")
    if png:
        L5.save_gantt(best.blocks, best.ops, best.Tp, png)
    return dict(forms=len(forms), trees=len(results), best=best, base=base, worst=worst,
                opt=len(opt), beam=r, evals=evals, truncated=truncated, results=results)


TESTS = [
    ("М4", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j"),
    ("Пам'ятка", "a*k - c*k + b*t - c*t - a*x + t*x"),
    ("А3", "a*b-2*a+b*c-c*2"),
    ("А5", "a/(b-1)-c/(b-1)+2/(b-1)-t"),
    ("А6", "a-b*k+b*t-f*f*5.9+f*q+g*f*5.9-g*q-f/(d+q-w)-g/(d+q-w)"),
    ("К4", "a + b*c + d + e*f*g + h*i + j*(k + L + m*(n-p*q+r) - s*t)"),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = print = console_out(color_enabled(args))
    args = [a for a in args if a != "--no-color"]
    opts = {"--limit": 300, "--beam": 8, "-n": 15}
    csv_path = png = None
    for k in list(opts):
        if k in args:
            i = args.index(k); opts[k] = int(args[i + 1]); del args[i:i + 2]
    if "--csv" in args:
        i = args.index("--csv"); csv_path = args[i + 1]; del args[i:i + 2]
    if "--png" in args:
        i = args.index("--png"); png = args[i + 1]; del args[i:i + 2]
    if "--units" in args:
        i = args.index("--units"); UNITS.update(L5.parse_kv(args[i + 1])); del args[i:i + 2]
    if "--times" in args:
        i = args.index("--times"); TIMES.update(L5.parse_kv(args[i + 1])); del args[i:i + 2]
    args = [a for a in args if a != "--"]
    kw = dict(limit=opts["--limit"], beam=opts["--beam"], n_show=opts["-n"], units=UNITS, times=TIMES)
    if args and args[0] == "--tests":
        for name, e in TESTS:
            print("=" * 78); print(f"Тест {name}"); print("=" * 78)
            process(e, **kw, out=out)
            print()
        return
    if args:
        process(" ".join(args), csv_path=csv_path, png=png, **kw, out=out)
        return
    print("Вибір оптимальної форми АВ для векторної системи (ЛР6). Порожній рядок — вихід.")
    while True:
        try:
            e = input("\n> ")
        except EOFError:
            break
        if not e.strip():
            break
        process(e, **kw, out=out)


if __name__ == "__main__":
    main()
