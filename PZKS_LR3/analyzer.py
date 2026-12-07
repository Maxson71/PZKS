# -*- coding: utf-8 -*-
"""
Запуск:
    python analyzer.py                 інтерактивний режим
    python analyzer.py "вираз"         аналіз одного виразу
    python analyzer.py "вираз" -v      + таблиця токенів і переходи автомата
    python analyzer.py --tests         прогін тестів із пам'ятки
    python analyzer.py --no-color ...  без кольорового виділення
"""
import os
import re
import sys
from dataclasses import dataclass
from enum import Enum

# ===========================================================================
#                              ТОКЕНИ
# ===========================================================================


class TokenType(Enum):
    NUMBER = "Константа"
    IDENT = "Змінна"
    FUNC = "Функція"
    OPERATOR = "Оператор"        # + - * /
    LPAREN = "Відкр. дужка"
    RPAREN = "Закр. дужка"
    COMMA = "Кома"
    INVALID = "Некоректний операнд"   # 2v, 1.2.3, .5 ... (займає місце операнда)
    UNKNOWN = "Невідомий символ"      # $ # ^ % [ ] ...
    END = "Кінець виразу"


@dataclass
class Token:
    type: TokenType
    value: str
    pos: int            # позиція першого символу (нумерація з 0)


@dataclass
class Error:
    pos: int
    message: str


OPERATORS = "+-*/"


# ===========================================================================
#                         ЛЕКСИЧНИЙ АНАЛІЗАТОР
# ===========================================================================

def is_ident_start(ch):
    return ch.isalpha() or ch == "_"


def is_ident_char(ch):
    return ch.isalnum() or ch == "_"


class Lexer:
    def __init__(self, text):
        self.text = text
        self.pos = 0
        self.tokens = []
        self.errors = []

    def error(self, pos, msg):
        self.errors.append(Error(pos, msg))

    def peek_nonspace(self, i):
        """Перший непробільний символ починаючи з позиції i (або '')."""
        while i < len(self.text) and self.text[i].isspace():
            i += 1
        return self.text[i] if i < len(self.text) else ""

    def tokenize(self):
        t = self.text
        while self.pos < len(t):
            ch = t[self.pos]
            if ch.isspace():                        # пробіли і табуляції пропускаються
                self.pos += 1
            elif ch.isdigit() or ch == ".":
                self.read_number()
            elif is_ident_start(ch):
                self.read_identifier()
            elif ch in OPERATORS:
                self.add(TokenType.OPERATOR, ch)
            elif ch == "(":
                self.add(TokenType.LPAREN, ch)
            elif ch == ")":
                self.add(TokenType.RPAREN, ch)
            elif ch == ",":
                self.add(TokenType.COMMA, ch)
            else:
                self.error(self.pos, f"Невідомий символ '{ch}'")
                self.add(TokenType.UNKNOWN, ch)
        self.tokens.append(Token(TokenType.END, "", len(t)))
        return self.tokens, self.errors

    def add(self, ttype, value):
        self.tokens.append(Token(ttype, value, self.pos))
        self.pos += 1

    # --- константи ---------------------------------------------------------
    def read_number(self):
        t, start = self.text, self.pos
        while self.pos < len(t) and (t[self.pos].isdigit() or t[self.pos] == "."):
            self.pos += 1
        # цифри, за якими йдуть літери: 2v, 6.07ab, 9f.89hgt -> некоректний ідентифікатор
        if self.pos < len(t) and is_ident_start(t[self.pos]):
            while self.pos < len(t) and (is_ident_char(t[self.pos]) or t[self.pos] == "."):
                self.pos += 1
            value = t[start:self.pos]
            if self.peek_nonspace(self.pos) == "(":
                self.error(start, f"Некоректний ідентифікатор функції '{value}'")
                self.tokens.append(Token(TokenType.FUNC, value, start))
            else:
                self.error(start, f"Некоректний ідентифікатор '{value}' "
                                  f"(ідентифікатор не може починатися з цифри)")
                self.tokens.append(Token(TokenType.INVALID, value, start))
            return

        value = t[start:self.pos]
        if self.peek_nonspace(self.pos) == "(":
            # 8(...) — число не може бути іменем функції
            self.error(start, f"Некоректний ідентифікатор функції '{value}'")
            self.tokens.append(Token(TokenType.FUNC, value, start))
            return

        valid = True
        if value == ".":
            self.error(start, "Одинична крапка не є константою")
            valid = False
        elif value.count(".") > 1:
            second_dot = value.index(".", value.index(".") + 1)
            self.error(start + second_dot,
                       f"Зайва десяткова крапка в дробовому числі '{value}'")
            valid = False
        elif value.startswith("."):
            self.error(start, f"Неповний запис дробового числа '{value}' "
                              f"(відсутня ціла частина)")
            valid = False
        elif value.endswith("."):
            self.error(start + len(value) - 1,
                       f"Неповний запис дробового числа '{value}' "
                       f"(відсутня дробова частина)")
            valid = False
        self.tokens.append(Token(TokenType.NUMBER if valid else TokenType.INVALID,
                                 value, start))

    # --- ідентифікатори та функції -----------------------------------------
    def read_identifier(self):
        t, start = self.text, self.pos
        while self.pos < len(t) and is_ident_char(t[self.pos]):
            self.pos += 1
        value = t[start:self.pos]
        is_func = self.peek_nonspace(self.pos) == "("
        if not value.isascii():
            what = "функції " if is_func else ""
            self.error(start, f"Некоректний ідентифікатор {what}'{value}' "
                              f"(допускаються лише латинські літери, цифри та '_')")
            self.tokens.append(Token(TokenType.FUNC if is_func else TokenType.INVALID,
                                     value, start))
            return
        self.tokens.append(Token(TokenType.FUNC if is_func else TokenType.IDENT,
                                 value, start))


# ===========================================================================
#                СИНТАКСИЧНИЙ АНАЛІЗАТОР — СКІНЧЕННИЙ АВТОМАТ
# ===========================================================================

class State(Enum):
    S0 = "S0: початок виразу"
    S1 = "S1: після операнда"
    S2 = "S2: після оператора"
    S3 = "S3: після '('"
    S4 = "S4: після 'f('"
    S5 = "S5: після ','"
    S6 = "S6: після імені функції"
    SF = "SF: кінець"


# Стани, у яких очікується операнд (і дозволений унарний + / -)
UNARY_ALLOWED = {State.S0, State.S3, State.S4, State.S5}


def show(tok):
    if tok is None:
        return "початку виразу"
    if tok.type == TokenType.END:
        return "кінця виразу"
    return f"'{tok.value}'"


def after(prev):
    """'після оператора '+''  /  'після '(''  тощо — для повідомлень."""
    if prev is None:
        return "на початку виразу"
    if prev.type == TokenType.OPERATOR:
        return f"після оператора '{prev.value}'"
    if prev.type == TokenType.COMMA:
        return "після ','"
    if prev.type == TokenType.UNKNOWN:
        return f"після невідомого символу '{prev.value}'"
    return f"після '{prev.value}'"


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.errors = []
        self.trace = []            # (стан, токен, новий стан)
        self.stack = []            # [(тип контексту 'group'|'func', позиція '(')]

    def error(self, pos, msg):
        self.errors.append(Error(pos, msg))

    # --- обробка закриваючої дужки (спільна для кількох станів) -----------
    def close_paren(self, tok):
        if not self.stack:
            self.error(tok.pos, "Закриваюча дужка не має парної відкриваючої")
        else:
            self.stack.pop()
        return State.S1

    # --- обробка коми -------------------------------------------------------
    def comma(self, tok):
        if not self.stack or self.stack[-1][0] != "func":
            self.error(tok.pos, "Кома поза списком аргументів функції")
        return State.S5

    def open_group(self, tok, kind="group"):
        self.stack.append((kind, tok.pos))
        return State.S3 if kind == "group" else State.S4

    def run(self):
        state = State.S0
        prev = None
        for tok in self.tokens:
            new = self.step(state, tok, prev)
            self.trace.append((state, tok, new))
            state = new
            if tok.type != TokenType.UNKNOWN or state == State.S2:
                prev = tok
            if state == State.SF:
                break
        for kind, pos in self.stack:
            self.error(pos, "Відкриваюча дужка не має парної закриваючої")
        return self.errors, self.trace

    # --- функція переходів автомата ----------------------------------------
    def step(self, st, tok, prev):
        tt = tok.type
        E = self.error
        operand = tt in (TokenType.NUMBER, TokenType.IDENT, TokenType.INVALID)

        # Невідомий символ після операнда автомат трактує як (невідомий) бінарний
        # оператор. Помилку про нього вже видав лексер, тому щоб не породжувати
        # каскаду, наступні оператор, ')', ',' чи кінець виразу не вважаються
        # "оператором після оператора".
        if (st == State.S2 and prev is not None and prev.type == TokenType.UNKNOWN
                and tt in (TokenType.OPERATOR, TokenType.RPAREN,
                           TokenType.COMMA, TokenType.END)):
            st = State.S1

        # S6: після імені функції обов'язково йде '(' (гарантує лексер)
        if st == State.S6:
            if tt == TokenType.LPAREN:
                return self.open_group(tok, "func")
            E(tok.pos, f"Після імені функції очікується '(', знайдено {show(tok)}")
            st = State.S1                         # відновлення: функція як операнд

        # ---------------- S1: після операнда або ')' -----------------------
        if st == State.S1:
            if tt == TokenType.OPERATOR:
                return State.S2
            if tt == TokenType.RPAREN:
                return self.close_paren(tok)
            if tt == TokenType.COMMA:
                return self.comma(tok)
            if tt == TokenType.END:
                return State.SF
            if tt == TokenType.UNKNOWN:           # невідомий оператор: a^b, a$b
                return State.S2
            if operand:
                E(tok.pos, f"Пропущено оператор між {show(prev)} та {show(tok)}")
                return State.S1
            if tt == TokenType.FUNC:
                E(tok.pos, f"Пропущено оператор між {show(prev)} та функцією '{tok.value}'")
                return State.S6
            if tt == TokenType.LPAREN:
                E(tok.pos, f"Пропущено оператор між {show(prev)} та '('")
                return self.open_group(tok)

        # ------- S0, S2, S3, S4, S5: очікується операнд --------------------
        if operand:
            return State.S1
        if tt == TokenType.FUNC:
            return State.S6
        if tt == TokenType.LPAREN:
            return self.open_group(tok)
        if tt == TokenType.UNKNOWN:
            return st                              # помилку вже видав лексер

        if tt == TokenType.OPERATOR:
            if tok.value in "+-" and st in UNARY_ALLOWED:
                return State.S2                    # унарний + / -
            if st == State.S0:
                E(tok.pos, f"Некоректний початок виразу: оператор '{tok.value}'")
            elif st == State.S2:
                E(tok.pos, f"Неочікуваний оператор '{tok.value}' {after(prev)}")
            else:
                E(tok.pos, f"Неочікуваний оператор '{tok.value}' {after(prev)}")
            return State.S2

        if tt == TokenType.RPAREN:
            if st == State.S0:
                E(tok.pos, "Некоректний початок виразу: закриваюча дужка ')'")
                return State.S0                    # дужку пропускаємо
            if st == State.S3:
                E(tok.pos, "Порожні дужки '()'")
                self.stack.pop()
                return State.S1
            if st == State.S4:                     # f() — функція без аргументів
                self.stack.pop()
                return State.S1
            if st == State.S5:
                E(tok.pos, "Пропущено аргумент функції, знайдено ')'")
                return self.close_paren(tok)
            E(tok.pos, f"Неочікуваний токен ')' {after(prev)}")   # S2
            return self.close_paren(tok)

        if tt == TokenType.COMMA:
            if st == State.S0:
                E(tok.pos, "Некоректний початок виразу: ','")
                return State.S0
            if st in (State.S4, State.S5):
                E(tok.pos, "Пропущено аргумент функції, знайдено ','")
                return State.S5
            E(tok.pos, f"Неочікуваний токен ',' {after(prev)}")   # S2, S3
            return State.S5

        if tt == TokenType.END:
            if st == State.S0:
                E(tok.pos, "Порожній вираз")
            else:
                E(tok.pos, f"Неочікуваний кінець виразу {after(prev)}")
            return State.SF

        raise AssertionError(f"Необроблений перехід {st} / {tok}")


# ===========================================================================
#                               ВИВЕДЕННЯ
# ===========================================================================

def analyze(expr):
    tokens, lex_errors = Lexer(expr).tokenize()
    syn_errors, trace = Parser(tokens).run()
    errors = sorted(lex_errors + syn_errors, key=lambda e: e.pos)
    return tokens, errors, trace


RED, BOLD, RESET = "\033[91m", "\033[1m", "\033[0m"
YELLOW, GREEN, BLUE, CYAN, DGREEN = "\033[93m", "\033[92m", "\033[94m", "\033[96m", "\033[32m"


# ---------------------------------------------------------------------------
#        Кольоровий вивід у консолі (використовується також)
# ---------------------------------------------------------------------------

def color_enabled(args=()):
    """Кольори вмикаються, якщо вивід іде в термінал і не задано --no-color."""
    on = "--no-color" not in args and sys.stdout.isatty()
    if on and os.name == "nt":
        os.system("")                      # вмикає ANSI-кольори в консолі Windows
    return on


_TIER = re.compile(r"^(\s?\d+ \|)(.*)$")
_EDGE = re.compile(r"^(\s+\|)(.*)$")
_OPS = re.compile(r"(?<![#\w])([+\-*/])(?=\s|$)")


def color_line(line):
    """Підсвічування рядка результатів: заголовки кроків — жовтим, успіх — зеленим,
    помилки — червоним, у псевдографіці дерева номери ярусів — зеленим,
    операції — синім."""
    if "\033[" in line:                   # рядок уже розфарбовано
        return line
    s = line.strip()
    if re.match(r"^\d\)|^Вираз:", line) or s.startswith("Знайдено помилок"):
        return f"{YELLOW}{line}{RESET}"
    if s.startswith("===") or re.match(r"^(Тест |--- Тест)", s):
        return f"{CYAN}{BOLD}{line}{RESET}"
    if "ПОМИЛКА" in line or ("^" in line and "~" in line) or "помилки (ЛР1)" in line:
        return f"{RED}{BOLD}{line}{RESET}"
    if ("<- оптимальна" in line or s.endswith(": OK") or ": OK (" in line or s.endswith(" OK")
            or ("збігаються" in line and "НЕ " not in line) or "Вираз коректний" in line):
        return f"{GREEN}{line}{RESET}"
    m = _TIER.match(line)
    if m:
        body = _OPS.sub(lambda x: f"{BLUE}{BOLD}{x.group(1)}{RESET}", m.group(2))
        return f"{DGREEN}{m.group(1)}{RESET}{body}"
    m = _EDGE.match(line)
    if m:
        return f"{DGREEN}{m.group(1)}{RESET}{m.group(2)}"
    return line


def console_out(color):
    """Функція виводу: print або print з підсвічуванням кожного рядка."""
    if not color:
        return print

    def out(text=""):
        for l in str(text).split("\n"):
            print(color_line(l))
    return out


def render(expr, errors, color=True):
    shown = expr.replace("\t", " ")
    n = len(shown)
    lines = []
    ruler = "".join(str(i % 10) for i in range(n + 1))
    marks = [" "] * (n + 1)
    err_pos = set()
    for e in errors:
        p = min(e.pos, n)
        marks[p] = "^"
        err_pos.add(p)
    if color:
        expr_line = "".join(f"{RED}{BOLD}{c}{RESET}" if i in err_pos else c
                            for i, c in enumerate(shown))
        point_line = f"{RED}{BOLD}{''.join(marks).rstrip()}{RESET}"
    else:
        expr_line, point_line = shown, "".join(marks).rstrip()
    lab = (lambda t: f"{DGREEN}{t}{RESET}") if color else (lambda t: t)
    lines.append(f"{lab('[pos]  ')} {ruler}")
    lines.append(f"{lab('[expr] ')} {expr_line}")
    lines.append(f"{lab('[point]')} {point_line}")
    lines.append("")
    if not errors:
        lines.append(f"{GREEN}Помилок не знайдено. Вираз коректний.{RESET}" if color
                     else "Помилок не знайдено. Вираз коректний.")
    else:
        lines.append(f"{YELLOW}Знайдено помилок: {len(errors)}{RESET}" if color
                     else f"Знайдено помилок: {len(errors)}")
        for e in errors:
            lines.append(f"  {e.message} на позиції {e.pos}")
    return "\n".join(lines)


def render_tokens(tokens):
    lines = ["Токени:"]
    for t in tokens[:-1]:
        lines.append(f"  {t.pos:>4}  {t.type.value:<20} {t.value}")
    return "\n".join(lines)


def render_trace(trace):
    lines = ["Переходи автомата:"]
    for s, tok, n in trace:
        label = "EOL" if tok.type == TokenType.END else show(tok)
        lines.append(f"  {s.value:<26} --{label:^7}-->  {n.value}")
    return "\n".join(lines)


# ===========================================================================
#                                ТЕСТИ
# ===========================================================================

SINGLE_TESTS = [
    "*a + nb -",
    "a ++ nb /* k -+/ g",
    "a^b$c - d#h + q%t + !b&(z|t)",
    "x + var1 + var_2 + _var_3 + var#4 + var!5 + 6var_ + $7 + ?8",
    "125 + 2nb - 0xAB * 0x0R + 0b010 * 0b20 + ABh * 0Rh + 010b*20b",
    "0.71/0.72.3 + .3 + 127.0.0.1*8. + 6.07ab - 9f.89hgt",
    ")a+b( -(g+h)(g-k))*()) + (-b(t-2*x*(5) + A[7][2-x]",
    "2(t) - f2(t) + g()/h(2, )*func(-t/q, f(4-t), -(x+2)*(y-2))",
]

GENERAL_TESTS = [
    "/a*b**c + m)*a*b + a*c - a*smn(j*k/m + m",
    '-cos(-&t))/(*(*f)(127.0.0.1, "/dev/null", (t==0)?4more_errors:b^2) - .5',
    "//(*0)- an*0p(a+b)-1.000.5//6(*f(-b, 1.8-0*(2-6) %1 + (++a)/(6x^2+4x-1) + d/dt*(smn(at+q)/(4cos(at)-ht^2)",
    "-(-5x((int*)exp())/t - 3.14.15k/(2x^2-5x-1)*y - A[N*(i++)+j]",
    "-(-exp(3et/4.0.2, 2i-1)/L + )((void*)*f()) + ((i++) + (++i/(i--))/k//) + 6.000.500.5",
    "**f(*k, -p+1, ))2.1.1 + 1.8q((-5x ++ i)",
    "/.1(2x^2-5x+7)-(-i)+ (j++)/0 - )(*f)(2, 7-x, )/q + send(-(2x+7)/A[j, i], 127.0.0.1 ) + )/",
    "*101*1#(t-q)(t+q)//dt - (int*)f(8t, -(k/h)A[i+6.]), exp(), ))(t-k*8.00.1/.0",
]

CORRECT_TESTS = [
    "a + b*(c - d)/2",
    "-(x + 1.5)*sin(y) - max(a, -b, 3)",
    "f() + g(h(x), (a+b)/c)",
    "\t_var_3 * (2.0 + rnd())",
]


def run_tests(color):
    print = console_out(color)
    groups = [("Коректні вирази", CORRECT_TESTS),
              ("Одиночні тести ЛР1", SINGLE_TESTS),
              ("Загальні тести ЛР1", GENERAL_TESTS)]
    for title, tests in groups:
        print("=" * 70)
        print(title)
        print("=" * 70)
        for i, expr in enumerate(tests, 1):
            print(f"\n--- Тест {i} ---")
            _, errors, _ = analyze(expr)
            print(render(expr, errors, color))
        print()


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    color = color_enabled(args)
    verbose = "-v" in args
    args = [a for a in args if a not in ("--no-color", "-v", "--")]

    if args and args[0] == "--tests":
        run_tests(color)
        return
    if args:
        expr = " ".join(args)
        tokens, errors, trace = analyze(expr)
        if verbose:
            print(render_tokens(tokens), "\n")
            print(render_trace(trace), "\n")
        print(render(expr, errors, color))
        return

    print("Лексичний та синтаксичний аналізатор арифметичних виразів (ЛР1, ПЗКС)")
    print("Введіть вираз (порожній рядок — вихід, префікс '?' — детальний режим).")
    while True:
        try:
            expr = input("\n> ")
        except EOFError:
            break
        if not expr.strip():
            break
        detail = expr.startswith("?")
        if detail:
            expr = expr[1:]
        tokens, errors, trace = analyze(expr)
        if detail:
            print(render_tokens(tokens), "\n")
            print(render_trace(trace), "\n")
        print(render(expr, errors, color))


if __name__ == "__main__":
    main()
