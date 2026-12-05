#!/usr/bin/env python3
"""Check Uni20 kernel execution declarations for duplicated static eligibility."""

from pathlib import Path
import re
import subprocess


# Work on declarations in tracked C++ sources, without requiring a configured
# build (the device and multiprecision providers may all be disabled locally).
TRIVIA = re.compile(r"""//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|(?<!\w)'(?:\\.|[^'\\\n])*'""", re.DOTALL)
DECL = re.compile(r"\b(?:KernelAttempt|auto|typename\s+\w+::result_type)\s+(?:try_kernel|prepare_kernel)\s*\(")
MARKER = re.compile(r"^\s*// Overload resolution:\s*\S")
CPP = {".h", ".hpp", ".cuh", ".cpp", ".cc", ".cu"}
REQUIRES_EXPR = re.compile(r"\brequires\s*(?:\([^{};]*\)\s*)?\{(?:[^{}]|\{[^{}]*\})*\}")
CONSTRAINED_AUTO = re.compile(r"\b(?!const\b|volatile\b)\w+(?:<[^()]*?>)?\s+auto\b")


def closing(text, start, left, right):
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == left) - (text[i] == right)
        if depth == 0:
            return i
    return len(text)


def annotated(source, start):
    # The reason sits immediately above the declaration and its Doxygen lines.
    line_start = source.rfind("\n", 0, start) + 1
    lines = source[:line_start].splitlines()
    while lines and lines[-1].lstrip().startswith("///"):
        lines.pop()
    return bool(lines and MARKER.match(lines[-1]))


def constrained_parameters(parameters, value_types):
    # Drop nested arguments before splitting top-level parameters. In particular
    # a constrained parameter can itself take a rank or several type arguments.
    while re.search(r"<[^<>]*>", parameters):
        parameters = re.sub(r"<[^<>]*>", "", parameters)
    type_params = set(re.findall(r"\b(?:class|typename)\s+(\w+)", parameters))
    for param in parameters.split(","):
        head = re.match(r"\s*(?:\w+::)*(\w+)", param)
        if (head and head[1] not in value_types and head[1] not in type_params
                and not re.fullmatch(r"u?int(?:8|16|32|64|max|ptr)_t", head[1])):
            return True
    return False


def violations(source, value_types):
    if "try_kernel" not in source and "prepare_kernel" not in source:
        return
    code = TRIVIA.sub(lambda m: re.sub(r"[^\n]", " ", m[0]), source)
    for decl in DECL.finditer(code):
        start = decl.start()
        end = closing(code, decl.end() - 1, "(", ")")
        suffix = re.split(r"[;{]", code[end + 1:], maxsplit=1)[0]
        constrained = re.search(r"\brequires\b", suffix) or CONSTRAINED_AUTO.search(code[decl.end():end])
        templates = list(re.finditer(r"\btemplate\s*<", code[:start]))
        if templates:
            template = templates[-1]
            close = closing(code, template.end() - 1, "<", ">")
            prefix = code[close + 1:start]
            # A leading requires-expression can contain semicolons and braces.
            prefix = REQUIRES_EXPR.sub("true", prefix)
            if close < start and not re.search(r"[{};]", prefix):
                start = template.start()
                constrained = constrained or re.search(r"\brequires\b", prefix)
                constrained = constrained or constrained_parameters(code[template.end():close], value_types)
        if constrained and not annotated(source, start):
            yield source.count("\n", 0, decl.start()) + 1


# C++ uses the same syntax for a constrained type parameter and a named-type
# non-type parameter. Recognize repository-defined types as well as builtins.
BUILTINS = set(("class typename template auto decltype const volatile bool char short int long signed unsigned "
                "float double size_t ptrdiff_t").split())
TYPE_DECL = re.compile(r"\b(?:enum(?:\s+class)?|struct|class|using)\s+(\w+)\s*(?=[:{;=])")


def main():
    root = Path(__file__).resolve().parents[1]
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().split("\0")
    sources = {p: (root / p).read_text() for p in paths if Path(p).suffix in CPP}
    value_types = BUILTINS.union(*(TYPE_DECL.findall(text) for text in sources.values()))
    for source in sources.values():
        value_types.difference_update(re.findall(r"\bconcept\s+(\w+)\s*=", source))
    failed = False
    for path, source in sources.items():
        for line in violations(source, value_types):
            print(f"{path}:{line}: put eligibility in kernel_accepts_types or explain the overload "
                  "with // Overload resolution: ...")
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
