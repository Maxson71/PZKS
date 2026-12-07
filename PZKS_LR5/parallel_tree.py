# -*- coding: utf-8 -*-
"""
ПЗКС, лабораторна робота №2.
Побудова дерева паралельної форми арифметичного виразу
(мінімальна висота, максимальна ширина).

Етапи:
  1. Лексичний і синтаксичний аналіз (ЛР1, модуль analyzer.py).
  2. Побудова дерева розбору з урахуванням пріоритетів операцій.
  3. Нормалізація: розкриття дужок із + та -, заміна віднімання на додавання
     протилежних доданків, ділення — на множення на обернені множники:
        a-(b-c)-d  ->  a + (-b) + c + (-d)
        a/(b/c)/d  ->  a * (1/b) * c * (1/d)
  4. Спрощення (константи, множники 0 та 1, зведення подібних доданків)
     і виявлення ділення на нуль.
  5. Балансування: доданки (множники) об'єднуються попарно, завжди дві
     найнижчі підтрамки першими — так отримується дерево мінімальної висоти.
     При цьому від'ємні доданки групуються: k-x-d-e -> (k-x)-(d+e),
     а обернені множники: f/g/h/q -> (f/g)/(h*q).

Запуск:
    python parallel_tree.py "вираз"          аналіз виразу
    python parallel_tree.py "вираз" --png tree.png   + рисунок дерева (Graphviz)
    python parallel_tree.py --tests          тести з пам'ятки
    python parallel_tree.py --no-simplify    без кроку спрощення
    python parallel_tree.py                  інтерактивний режим
"""
import heapq
import math
import random
import shutil
import subprocess
import sys

from analyzer import analyze, render as render_lab1, color_enabled, console_out, TokenType

# ===========================================================================
#                 ДЕРЕВО РОЗБОРУ (з урахуванням пріоритетів)
# ===========================================================================


class Node:
    """Вузол дерева.
    kind: 'num' | 'var' | 'func' | 'neg' | 'bin'      — дерево розбору;
          'sum' | 'prod'                              — нормалізована форма.
    sum.items  = [(neg, node)] — доданок зі знаком (neg=True означає «мінус»);
    prod.items = [(inv, node)] — множник (inv=True означає «ділити на»).
    span = (start, end) — фрагмент вихідного рядка, з якого отримано вузол."""

    def __init__(self, kind, value=None, items=None, op=None, span=(0, 0)):
        self.kind, self.value, self.items, self.op, self.span = kind, value, items, op, span

    def __repr__(self):
        return to_str(self)


class SyntaxParser:
    """Рекурсивний спуск по токенах ЛР1 (вираз уже перевірено на помилки).
         вираз   = доданок { ("+"|"-") доданок }
         доданок = унарний { ("*"|"/") унарний }
         унарний = ["+"|"-"] унарний | первинний
         первинний = число | змінна | функція "(" [вираз {"," вираз}] ")" | "(" вираз ")"
    """

    def __init__(self, tokens):
        self.t = [tk for tk in tokens if tk.type != TokenType.END]
        self.i = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self):
        tk = self.t[self.i]
        self.i += 1
        return tk

    def parse(self):
        node = self.expr()
        assert self.peek() is None
        return node

    def expr(self):
        left = self.term()
        while self.peek() and self.peek().type == TokenType.OPERATOR and self.peek().value in "+-":
            op = self.take().value
            right = self.term()
            left = Node("bin", op=op, items=[left, right], span=(left.span[0], right.span[1]))
        return left

    def term(self):
        left = self.unary()
        while self.peek() and self.peek().type == TokenType.OPERATOR and self.peek().value in "*/":
            op = self.take().value
            right = self.unary()
            left = Node("bin", op=op, items=[left, right], span=(left.span[0], right.span[1]))
        return left

    def unary(self):
        tk = self.peek()
        if tk.type == TokenType.OPERATOR and tk.value in "+-":
            self.take()
            x = self.unary()
            if tk.value == "+":
                return x
            return Node("neg", items=[x], span=(tk.pos, x.span[1]))
        return self.primary()

    def primary(self):
        tk = self.take()
        if tk.type == TokenType.NUMBER:
            return Node("num", value=float(tk.value), span=(tk.pos, tk.pos + len(tk.value)))
        if tk.type == TokenType.IDENT:
            return Node("var", value=tk.value, span=(tk.pos, tk.pos + len(tk.value)))
        if tk.type == TokenType.FUNC:
            self.take()                                   # '('
            args = []
            if self.peek().type != TokenType.RPAREN:
                args.append(self.expr())
                while self.peek().type == TokenType.COMMA:
                    self.take()
                    args.append(self.expr())
            end = self.take()                             # ')'
            return Node("func", value=tk.value, items=args, span=(tk.pos, end.pos + 1))
        if tk.type == TokenType.LPAREN:
            inner = self.expr()
            end = self.take()
            inner.span = (tk.pos, end.pos + 1)           # фрагмент разом із дужками
            return inner
        raise AssertionError(f"неочікуваний токен {tk}")


# ===========================================================================
#        НОРМАЛІЗАЦІЯ: розкриття дужок, заміна "-" та "/"
# ===========================================================================

def make_sum(items, span):
    """Сума зі знаками; вкладені суми розкриваються (розкриття дужок з + та -)."""
    out = []
    for neg, n in items:
        if n.kind == "sum":
            out.extend((neg ^ m, t) for m, t in n.items)
        else:
            out.append((neg, n))
    if len(out) == 1 and not out[0][0]:
        return out[0][1]
    return Node("sum", items=out, span=span)


def make_prod(items, span):
    """Добуток з оберненими множниками; вкладені добутки розкриваються,
    знак мінус виноситься за добуток."""
    sign, out = False, []
    for inv, f in items:
        if f.kind == "sum" and len(f.items) == 1:        # -x як множник
            s, f = f.items[0]
            sign ^= s
        if f.kind == "prod":
            out.extend((inv ^ i, g) for i, g in f.items)
        else:
            out.append((inv, f))
    if len(out) == 1 and not out[0][0]:
        p = out[0][1]
    else:
        p = Node("prod", items=out, span=span)
    return Node("sum", items=[(True, p)], span=span) if sign else p


def normalize(n):
    k = n.kind
    if k in ("num", "var"):
        return n
    if k == "func":
        return Node("func", value=n.value, items=[normalize(a) for a in n.items], span=n.span)
    if k == "neg":
        return make_sum([(True, normalize(n.items[0]))], n.span)
    l, r = (normalize(x) for x in n.items)
    if n.op in "+-":
        return make_sum([(False, l), (n.op == "-", r)], n.span)
    return make_prod([(False, l), (n.op == "/", r)], n.span)


# ===========================================================================
#                 СПРОЩЕННЯ ТА ВИЯВЛЕННЯ ДІЛЕННЯ НА НУЛЬ
# ===========================================================================

class ZeroDivision:
    def __init__(self, span):
        self.span = span          # фрагмент-знаменник, що дорівнює нулю


def num(v, span=(0, 0)):
    return Node("num", value=float(v), span=span)


def simplify(n, errors):
    k = n.kind
    if k in ("num", "var"):
        return n
    if k == "func":
        return Node("func", value=n.value, items=[simplify(a, errors) for a in n.items], span=n.span)
    if k == "prod":
        return simplify_prod(n, errors)
    if k == "sum":
        return simplify_sum(n, errors)
    raise AssertionError(k)


def simplify_prod(n, errors):
    sign, flat = False, []
    for inv, f in n.items:
        f = simplify(f, errors)
        if f.kind == "sum" and len(f.items) == 1:
            s, f = f.items[0]
            sign ^= s
        if f.kind == "prod":
            flat.extend((inv ^ i, g) for i, g in f.items)
        else:
            flat.append((inv, f))

    num_c, den_c = 1.0, 1.0
    num_pos = den_pos = None
    zero = False
    rest = []                       # (позиція, inv, вузол)
    for idx, (inv, f) in enumerate(flat):
        if f.kind == "num":
            if inv:
                if f.value == 0:
                    errors.append(ZeroDivision(f.span))
                    continue
                den_c *= f.value
                den_pos = idx if den_pos is None else den_pos
            else:
                if f.value == 0:
                    zero = True
                num_c *= f.value
                num_pos = idx if num_pos is None else num_pos
        else:
            rest.append((idx, inv, f))
    if zero:
        return num(0, n.span)

    if num_pos is not None and num_c != 1:
        c = num_c / den_c
        if c != 1 or not rest:
            rest.append((num_pos, False, num(c)))
    elif den_pos is not None and den_c != 1:          # e/2 залишається діленням
        rest.append((den_pos, True, num(den_c)))
    elif not rest:
        return num(1, n.span)
    rest.sort(key=lambda x: x[0])
    items = [(inv, f) for _, inv, f in rest]
    if len(items) == 1 and not items[0][0]:
        p = items[0][1]
    else:
        p = Node("prod", items=items, span=n.span)
    return Node("sum", items=[(True, p)], span=n.span) if sign else p


def split_coef(t):
    """Доданок -> (числовий коефіцієнт, список нечислових множників)."""
    if t.kind == "num":
        return t.value, []
    if t.kind == "prod":
        c, core = 1.0, []
        for inv, f in t.items:
            if f.kind == "num":
                c = c / f.value if inv else c * f.value
            else:
                core.append((inv, f))
        return c, core
    return 1.0, [(False, t)]


def core_key(core):
    return "*".join(sorted(("/" if inv else "") + to_str(f) for inv, f in core))


def simplify_sum(n, errors):
    flat = []
    for neg, t in n.items:
        t = simplify(t, errors)
        if t.kind == "sum":
            flat.extend((neg ^ m, s) for m, s in t.items)
        else:
            flat.append((neg, t))

    groups = {}                    # key -> [позиція, сумарний коеф., кількість, (neg, t), core]
    const, const_pos, const_cnt = 0.0, None, 0
    for idx, (neg, t) in enumerate(flat):
        c, core = split_coef(t)
        c = -c if neg else c
        if not core:
            const += c
            const_cnt += 1
            const_pos = idx if const_pos is None else const_pos
            continue
        key = core_key(core)
        if key in groups:
            g = groups[key]
            g[1] += c
            g[2] += 1
        else:
            groups[key] = [idx, c, 1, (neg, t), core]

    out = []
    for idx, c, cnt, orig, core in groups.values():
        if cnt == 1:
            out.append((idx, orig))                      # без змін
        elif abs(c) > 1e-12:                             # зведення подібних
            neg, c = c < 0, abs(c)
            items = ([] if c == 1 else [(False, num(c))]) + core
            if len(items) == 1 and not items[0][0]:
                t = items[0][1]
            else:
                t = Node("prod", items=items)
            out.append((idx, (neg, t)))
    if const_cnt and abs(const) > 1e-12:
        out.append((const_pos, (const < 0, num(abs(const)))))
    out.sort(key=lambda x: x[0])
    items = [x for _, x in out]
    if not items:
        return num(0, n.span)
    if len(items) == 1 and not items[0][0]:
        return items[0][1]
    return Node("sum", items=items, span=n.span)


# ===========================================================================
#                ПОБУДОВА ДЕРЕВА ПАРАЛЕЛЬНОЇ ФОРМИ
# ===========================================================================

class T:
    """Вузол дерева паралельної форми. op=None — лист."""
    _ids = 0

    def __init__(self, label, children=(), op=None):
        self.label, self.children, self.op = label, list(children), op
        self.height = 0 if not self.children and op is None else \
            1 + max((c.height for c in self.children), default=0)
        T._ids += 1
        self.id = T._ids


def leaf(label):
    return T(label)


def combine(items, kind):
    """items: [(flag, T)], flag = мінус (для суми) або ділення (для добутку).
    Жадібне попарне об'єднання двох найнижчих піддерев — дає мінімальну висоту."""
    if len(items) > 1 and all(f for f, _ in items):
        # Усі доданки від'ємні (усі множники обернені): порівнюємо два варіанти —
        # унарна операція над коренем або над найнижчим елементом.
        a = _combine(items, kind)
        j = min(range(len(items)), key=lambda i: items[i][1].height)
        t = items[j][1]
        t = T("-", [t], "neg") if kind == "sum" else T("/", [leaf("1"), t], "/")
        b = _combine(items[:j] + [(False, t)] + items[j + 1:], kind)
        return b if b.height <= a.height else a
    return _combine(items, kind)


def _combine(items, kind):
    heap = [(t.height, i, flag, t) for i, (flag, t) in enumerate(items)]
    heapq.heapify(heap)
    while len(heap) > 1:
        h1, i1, f1, a = heapq.heappop(heap)
        h2, i2, f2, b = heapq.heappop(heap)
        if i2 < i1:                                    # зберігаємо порядок запису
            f1, a, f2, b, i1, i2 = f2, b, f1, a, i2, i1
        if kind == "sum":
            if not f1 and not f2:   node, flag = T("+", [a, b], "+"), False
            elif not f1 and f2:     node, flag = T("-", [a, b], "-"), False
            elif f1 and not f2:     node, flag = T("-", [b, a], "-"), False
            else:                   node, flag = T("+", [a, b], "+"), True
        else:
            if not f1 and not f2:   node, flag = T("*", [a, b], "*"), False
            elif not f1 and f2:     node, flag = T("/", [a, b], "/"), False
            elif f1 and not f2:     node, flag = T("/", [b, a], "/"), False
            else:                   node, flag = T("*", [a, b], "*"), True
        heapq.heappush(heap, (node.height, i1, flag, node))
    _, _, flag, t = heap[0]
    if flag:
        if kind == "sum":
            return T("-", [t], "neg")                    # унарний мінус
        return T("/", [leaf("1"), t], "/")
    return t


def build(n):
    k = n.kind
    if k == "num":
        return leaf(fmt(n.value))
    if k == "var":
        return leaf(n.value)
    if k == "func":
        return T(n.value + ("()" if not n.items else ""), [build(a) for a in n.items], "func")
    if k == "sum":
        return combine([(neg, build(t)) for neg, t in n.items], "sum")
    if k == "prod":
        return combine([(inv, build(f)) for inv, f in n.items], "prod")
    raise AssertionError(k)


def seq_tree(n):
    """Дерево розбору 'як записано' (послідовне обчислення, ліва асоціативність)."""
    k = n.kind
    if k == "num":
        return leaf(fmt(n.value))
    if k == "var":
        return leaf(n.value)
    if k == "func":
        return T(n.value + ("()" if not n.items else ""), [seq_tree(a) for a in n.items], "func")
    if k == "neg":
        return T("-", [seq_tree(n.items[0])], "neg")
    return T(n.op, [seq_tree(x) for x in n.items], n.op)


# ===========================================================================
#                         ДОПОМІЖНІ ФУНКЦІЇ
# ===========================================================================

def fmt(v):
    if abs(v - round(v)) < 1e-12:
        return str(int(round(v)))
    return f"{v:.10g}"


def to_str(n):
    """Нормалізований вузол -> рядок."""
    k = n.kind
    if k == "num":
        return fmt(n.value)
    if k == "var":
        return n.value
    if k == "func":
        return f"{n.value}({', '.join(to_str(a) for a in n.items)})"
    if k == "sum":
        s = ""
        for i, (neg, t) in enumerate(n.items):
            part = to_str(t)
            if i == 0:
                s = ("-" if neg else "") + part
            else:
                s += (" - " if neg else " + ") + part
        return s
    if k == "prod":
        s = ""
        for i, (inv, f) in enumerate(n.items):
            part = to_str(f)
            if f.kind == "sum":
                part = f"({part})"
            if i == 0:
                s = ("1/" if inv else "") + part
            else:
                s += ("/" if inv else "*") + part
        return s
    if k == "neg":
        x = n.items[0]
        return f"-({to_str(x)})" if x.kind == "neg" else "-" + to_str(x)
    if k == "bin":
        return f"({to_str(n.items[0])}{n.op}{to_str(n.items[1])})"
    raise AssertionError(k)


PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def tree_str(t):
    """Дерево паралельної форми -> рядок з дужками, що задають порядок."""
    if t.op is None:
        return t.label
    if t.op == "func":
        if not t.children:
            return t.label
        return f"{t.label}({', '.join(tree_str(c) for c in t.children)})"
    if t.op == "neg":
        c = t.children[0]
        s = tree_str(c)
        return f"-({s})" if c.op is not None and c.op != "func" else "-" + s
    # Дужки ставляться навколо кожної дочірньої операції того ж або нижчого
    # пріоритету — так рядок явно показує групування в дереві.
    p = PREC[t.op]
    a, b = t.children
    sa, sb = tree_str(a), tree_str(b)
    if a.op in PREC and PREC[a.op] <= p:
        sa = f"({sa})"
    if (b.op in PREC and PREC[b.op] <= p) or b.op == "neg":
        sb = f"({sb})"
    return f"{sa} {t.op} {sb}" if p == 1 else f"{sa}{t.op}{sb}"


def all_nodes(t):
    yield t
    for c in t.children:
        yield from all_nodes(c)


def stats(t):
    """(висота, кількість операцій, кількість операцій на кожному ярусі)."""
    ops = [n for n in all_nodes(t) if n.op is not None]
    tiers = [0] * (t.height + 1)
    for n in ops:
        tiers[n.height] += 1
    return t.height, len(ops), tiers[1:]


# ---------------- обчислення (перевірка еквівалентності) ------------------

MATH = {"sin": math.sin, "cos": math.cos, "tg": math.tan, "tan": math.tan,
        "exp": lambda x: math.exp(min(x, 50)), "sqrt": lambda x: math.sqrt(abs(x)),
        "abs": abs, "ln": lambda x: math.log(abs(x) + 1e-9),
        "log": lambda x: math.log(abs(x) + 1e-9)}


def call(name, args):
    if name in MATH and len(args) == 1:
        return MATH[name](args[0])
    # довільна функція — детермінована "випадкова" функція аргументів
    return sum((i + 1.3) * a for i, a in enumerate(args)) + len(name) * 0.7


def eval_ast(n, env):
    k = n.kind
    if k == "num":
        return n.value
    if k == "var":
        return env[n.value]
    if k == "func":
        return call(n.value, [eval_ast(a, env) for a in n.items])
    if k == "neg":
        return -eval_ast(n.items[0], env)
    a, b = (eval_ast(x, env) for x in n.items)
    return {"+": a + b, "-": a - b, "*": a * b}[n.op] if n.op != "/" else a / b


def eval_tree(t, env):
    if t.op is None:
        try:
            return float(t.label)
        except ValueError:
            return env[t.label]
    v = [eval_tree(c, env) for c in t.children]
    if t.op == "func":
        return call(t.label.rstrip("()"), v)
    if t.op == "neg":
        return -v[0]
    a, b = v
    return {"+": a + b, "-": a - b, "*": a * b}[t.op] if t.op != "/" else a / b


def variables(n, acc):
    if n.kind == "var":
        acc.add(n.value)
    for x in (n.items or []):
        variables(x, acc)
    return acc


def check_equivalence(ast, tree, trials=20):
    names = sorted(variables(ast, set()))
    rng = random.Random(1)
    done = 0
    for _ in range(trials * 3):
        env = {v: rng.uniform(0.5, 9.5) for v in names}
        try:
            x, y = eval_ast(ast, env), eval_tree(tree, env)
        except (ZeroDivisionError, OverflowError, ValueError):
            continue
        if not math.isclose(x, y, rel_tol=1e-7, abs_tol=1e-7):
            return False, done, (x, y)
        done += 1
        if done == trials:
            break
    return True, done, None


# ===========================================================================
#                          ВІЗУАЛІЗАЦІЯ ДЕРЕВА
# ===========================================================================

def draw_ascii(t, row_gap=3):
    """Дерево зверху вниз: корінь угорі, усі листи — в нижньому рядку,
    операція розміщується на рядку свого ярусу."""
    leaves = [n for n in all_nodes(t) if not n.children]      # листи та f()
    pos, cursor = {}, 0
    for lf in leaves:
        w = len(lf.label)
        pos[lf.id] = cursor + w // 2
        cursor += w + 2

    def place(n):
        if n.id in pos:
            return pos[n.id]
        xs = [place(c) for c in n.children]
        pos[n.id] = (xs[0] + xs[-1]) // 2 if xs else 0
        return pos[n.id]
    place(t)

    H = t.height
    rows = H * row_gap + 1
    width = max(cursor, max(pos.values()) + 4) + 2
    grid = [[" "] * width for _ in range(rows)]
    row_of = lambda n: (H - n.height) * row_gap

    for n in all_nodes(t):
        for c in n.children:
            r0, r1 = row_of(n), row_of(c)
            x0, x1 = pos[n.id], pos[c.id]
            ch = "/" if x1 < x0 else "\\" if x1 > x0 else "|"
            for r in range(r0 + 1, r1):
                f = (r - r0) / (r1 - r0)
                x = round(x0 + (x1 - x0) * f)
                if grid[r][x] == " ":
                    grid[r][x] = ch
    for n in all_nodes(t):
        lab = n.label
        r, x = row_of(n), pos[n.id] - len(lab) // 2
        for i, ch in enumerate(lab):
            if 0 <= x + i < width:
                grid[r][x + i] = ch
    lines = []
    for r in range(rows):
        tier = H - r // row_gap if r % row_gap == 0 else None
        prefix = f"{tier:>2} | " if tier is not None else "   | "
        lines.append(prefix + "".join(grid[r]).rstrip())
    return "\n".join(lines)


def draw_table(t):
    """Табличний вигляд (як у пам'ятці): стовпці — листи, рядки — яруси.
    Операція записується в стовпець останнього листа свого лівого піддерева."""
    leaves = [n for n in all_nodes(t) if not n.children]
    col = {lf.id: i for i, lf in enumerate(leaves)}

    def last_leaf(n):
        return col[n.id] if n.id in col else last_leaf(n.children[-1])

    def first_leaf(n):
        return col[n.id] if n.id in col else first_leaf(n.children[0])

    cells = {}
    for n in all_nodes(t):
        if n.op is None:
            continue
        c = last_leaf(n.children[0]) if len(n.children) > 1 else first_leaf(n)
        lab = "-" if n.op == "neg" else n.label
        cells.setdefault((n.height, c), []).append(lab)
    w = [max(len(lf.label), 1) + 2 for lf in leaves]
    for (h, c), labs in cells.items():
        w[c] = max(w[c], len(",".join(labs)) + 2)
    lines = ["     " + "".join(lf.label.ljust(w[i]) for i, lf in enumerate(leaves))]
    lines.append("     " + "".join("-" * (w[i] - 1) + " " for i in range(len(leaves))))
    for h in range(1, t.height + 1):
        lines.append(f"{h:>3}: " + "".join(",".join(cells.get((h, i), [])).ljust(w[i])
                                           for i in range(len(leaves))).rstrip())
    return "\n".join(lines)


def to_dot(t, title=""):
    """Опис дерева мовою Graphviz DOT: яруси розміщено на окремих рівнях."""
    L = ['digraph T {', ' rankdir=TB; ordering=out; nodesep=0.25; ranksep=0.45;',
         ' node [fontname="DejaVu Sans"]; edge [arrowhead=none, color="#444444"];']
    if title:
        L.append(f' labelloc=t; label="{title}"; fontname="DejaVu Sans"; fontsize=14;')
    H = t.height
    for h in range(H, -1, -1):
        L.append(f' tier{h} [shape=plaintext, fontsize=11, fontcolor="#666666", '
                 f'label="{"ярус " + str(h) if h else "листи"}"];')
    L.append(" " + " -> ".join(f"tier{h}" for h in range(H, -1, -1)) + " [style=invis];")
    by_tier = {}
    leaves = []
    for n in all_nodes(t):
        lab = n.label.replace('"', '\\"')
        if n.op is None:
            L.append(f' n{n.id} [shape=plaintext, fontsize=14, label="{lab}"];')
            leaves.append(n)
        else:
            shape = "box" if n.op == "func" else "circle"
            L.append(f' n{n.id} [shape={shape}, style=filled, fillcolor="#eef3fb", '
                     f'color="#3b5b92", fontsize=13, width=0.42, fixedsize={"false" if n.op == "func" else "true"}, label="{lab}"];')
        by_tier.setdefault(n.height if n.op is not None else 0, []).append(n)
    for h, ns in by_tier.items():
        L.append(f' {{rank=same; tier{h}; ' + "; ".join(f"n{n.id}" for n in ns) + "}")
    if len(leaves) > 1:
        L.append(" " + " -> ".join(f"n{n.id}" for n in leaves) + " [style=invis];")
    for n in all_nodes(t):
        for c in n.children:
            L.append(f" n{n.id} -> n{c.id};")
    L.append("}")
    return "\n".join(L)


def save_png(t, path, title=""):
    if not shutil.which("dot"):
        print("  (Graphviz не встановлено — рисунок не створено; опис збережено у .dot)")
        with open(path.rsplit(".", 1)[0] + ".dot", "w", encoding="utf-8") as f:
            f.write(to_dot(t, title))
        return False
    subprocess.run(["dot", "-Tpng", "-Gdpi=150", "-o", path], input=to_dot(t, title).encode("utf-8"),
                   check=True)
    return True


# ===========================================================================
#                              ГОЛОВНИЙ АЛГОРИТМ
# ===========================================================================

def const_value(n):
    if n.kind == "num":
        return n.value
    if n.kind == "sum" and len(n.items) == 1 and n.items[0][1].kind == "num":
        return -n.items[0][1].value
    return None


def underline(expr, spans):
    marks = [" "] * (len(expr) + 1)
    for a, b in spans:
        for i in range(a, max(b, a + 1)):
            marks[i] = "~"
        marks[a] = "^"
    return "".join(marks).rstrip()


def top_term(ast_norm, span):
    """Доданок верхнього рівня, що містить фрагмент span."""
    items = ast_norm.items if ast_norm.kind == "sum" else [(False, ast_norm)]
    for _, t in items:
        if t.span[0] <= span[0] and span[1] <= t.span[1]:
            return t.span
    return ast_norm.span


def process(expr, simplify_on=True, png=None, out=print):
    out(f"Вираз: {expr}")
    tokens, errors, _ = analyze(expr)
    if errors:
        out("Вираз містить лексичні/синтаксичні помилки (ЛР1) — побудова дерева неможлива:")
        out(render_lab1(expr, errors, color=False))
        return None

    ast = SyntaxParser(tokens).parse()
    seq = seq_tree(ast)
    h0, n0, _ = stats(seq)
    out(f"\n1) Дерево розбору (послідовна форма): висота {h0}, операцій {n0}")
    out(f"   {to_str(ast)}")

    norm = normalize(ast)
    out(f"\n2) Розкриття дужок, заміна віднімання й ділення:")
    out(f"   {to_str(norm)}")

    errs = []
    simp = simplify(norm, errs)
    if errs:
        out("\nПОМИЛКА: ділення на нуль.")
        out(f"   {expr}")
        out(f"   {underline(expr, [e.span for e in errs])}")
        for e in errs:
            tt = top_term(norm, e.span)
            out(f"   - у доданку '{expr[tt[0]:tt[1]].strip()}' знаменник "
                f"'{expr[e.span[0]:e.span[1]]}' дорівнює нулю (позиція {e.span[0]})")
        out("   Виправте ці доданки та повторіть аналіз.")
        return None

    target = norm
    if simplify_on:
        if to_str(simp) != to_str(norm):
            out(f"\n3) Спрощення:\n   {to_str(simp)}")
        else:
            out("\n3) Спрощення: вираз не змінився")
        cval = const_value(simp)
        if cval is not None:
            out(f"   Вираз зводиться до константи {fmt(cval)}; нижче — дерево "
                f"паралельної форми без згортання констант.")
        else:
            target = simp

    tree = build(target)
    h, n, tiers = stats(tree)
    out(f"\n4) Дерево паралельної форми:\n   {tree_str(tree)}\n")
    out(draw_ascii(tree))
    out("\n   Табличний вигляд (стовпці — листи, рядки — яруси):")
    out("\n".join("   " + l for l in draw_table(tree).split("\n")))
    out(f"\n   Висота (кількість ярусів): {h}   (послідовна форма: {h0})")
    out(f"   Кількість операцій: {n}   ширина (макс. операцій в ярусі): {max(tiers, default=0)}")
    out("   Операцій по ярусах: " + ", ".join(f"{i + 1}: {c}" for i, c in enumerate(tiers)))
    if h:
        out(f"   Прискорення відносно послідовного виконання: Kп = {n0}/{h} = {n0 / h:.2f}")

    ok, cnt, bad = check_equivalence(ast, tree)
    names = variables(ast, set())
    if not names:
        val = eval_tree(tree, {})
        out(f"\n5) Значення: вихідний вираз = {fmt(eval_ast(ast, {}))}, "
            f"дерево паралельної форми = {fmt(val)}  -> {'збігаються' if ok else 'НЕ збігаються'}")
    else:
        out(f"\n5) Перевірка еквівалентності на {cnt} випадкових наборах значень змінних: "
            f"{'OK' if ok else 'ПОМИЛКА ' + str(bad)}")
    if png:
        if save_png(tree, png):
            out(f"   Рисунок дерева збережено у {png}")
    return tree


TESTS = [
    ("М1", "a+b+c+d+e+f+g+h"),
    ("М2", "a-b-c-d-e-f-g-h"),
    ("М3", "a/b/c/d/e/f/g/h"),
    ("М4", "a*(b-4) - 2*b*c - c*d - a*c*d/e/f/g - g-h-i-j"),
    ("P1", "a+(b+c+d+(e+f)+g)+h"),
    ("P2", "a-((b-c-d)-(e-f)-g)-h"),
    ("E1", "5040/8/7/6/5/4/3/2"),
    ("E2", "10-9-8-7-6-5-4-3-2-1"),
    ("E3", "64-(32-16)-8-(4-2-1)"),
    ("S1", "-(-i)/1.0 + 0 - 0*k*h + 2 - 4.8/2 + 1*e/2"),
    ("S2", "a*2/0 + b/(b+b*0-1*b) - 1/(c*2*4.76*(1-2+1))"),
    ("Пам'ятка", "a+b*c + k - x - d - e - f/g/h/q"),
    ("Рис. 1", "(A+B)+C/D+G+(K/L+M+N)"),
]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    out = print = console_out(color_enabled(args))
    args = [a for a in args if a != "--no-color"]
    simplify_on = "--no-simplify" not in args
    png = None
    if "--png" in args:
        i = args.index("--png")
        png = args[i + 1]
        del args[i:i + 2]
    args = [a for a in args if a not in ("--no-simplify", "--")]

    if args and args[0] == "--tests":
        for name, e in TESTS:
            print("=" * 78)
            print(f"Тест {name}")
            print("=" * 78)
            process(e, simplify_on, out=out)
            print()
        return
    if args:
        process(" ".join(args), simplify_on, png, out=out)
        return
    print("Побудова дерева паралельної форми (ЛР2, ПЗКС). Порожній рядок — вихід.")
    while True:
        try:
            expr = input("\n> ")
        except EOFError:
            break
        if not expr.strip():
            break
        process(expr, simplify_on, out=out)


if __name__ == "__main__":
    main()
