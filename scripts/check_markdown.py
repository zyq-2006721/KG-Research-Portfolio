
import re
import argparse
from pathlib import Path

# 仓库根目录
ROOT = Path(__file__).resolve().parent.parent

# 识别 Markdown 代码块
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

# 识别已有数学公式、行内代码和 LaTeX 行内公式
INLINE = re.compile(
    r"(?P<github>\$`.*?`\$)"
    r"|(?P<code>(?P<tick>`+).*?(?P=tick))"
    r"|(?P<math>(?<!\\)\$(?!\$)(?:\\.|[^$\\])+?\$(?!\$))"
    r"|(?P<latex>(?<!\\)\\\(.*?\\\))"
)


def get_markdown_files():
    """仅扫描论文笔记、知识库和仓库首页。"""
    files = []

    for folder in ["papers", "knowledge"]:
        directory = ROOT / folder

        if directory.exists():
            files.extend(directory.rglob("*.md"))

    readme = ROOT / "README.md"

    if readme.exists():
        files.append(readme)

    return sorted(set(files))


def check_formula(formula, line_number, warnings):
    """检查公式中常见的括号和环境错误。"""

    depth = 0

    for char in re.findall(r"(?<!\\)[{}]", formula):
        if char == "{":
            depth += 1
        else:
            depth -= 1

        if depth < 0:
            break

    if depth != 0:
        warnings.append(
            (line_number, "数学公式花括号可能不匹配")
        )

    # 检查 aligned、cases、matrix 等 LaTeX 环境
    stack = []

    for action, name in re.findall(
        r"\\(begin|end)\{([^}]+)\}", formula
    ):
        if action == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            warnings.append(
                (line_number, "LaTeX 环境不匹配")
            )
            return

    if stack:
        warnings.append(
            (line_number, "LaTeX 环境未闭合")
        )


def process_inline(line, number, warnings):
    """修复行内公式，保护代码和已有公式。"""

    result = []
    last = 0
    is_table = line.strip().startswith("|")

    for match in INLINE.finditer(line):

        plain = line[last:match.start()]

        if re.search(r"(?<!\\)\$", plain):
            warnings.append(
                (number, "可能存在未闭合的美元符号")
            )

        result.append(plain)

        token = match.group()

        if match.group("latex"):
            formula = token[2:-2]
            token = "$" + formula + "$"

        elif match.group("github"):
            formula = token[2:-2]

        elif match.group("math"):
            formula = token[1:-1]

        else:
            # 普通行内代码保持不变
            result.append(token)
            last = match.end()
            continue

        check_formula(formula, number, warnings)

        if is_table and "|" in formula:
            warnings.append(
                (number, "表格公式中存在竖线，建议检查")
            )

        result.append(token)
        last = match.end()

    remaining = line[last:]

    if re.search(r"(?<!\\)\$", remaining):
        warnings.append(
            (number, "可能存在未闭合的美元符号")
        )

    if re.search(r"(?<!\\)\\[()\[\]]", remaining):
        warnings.append(
            (number, "存在未识别或未闭合的 LaTeX 分隔符")
        )

    result.append(remaining)

    return "".join(result)


def check_file(path, fix=False):
    """检查单个 Markdown 文件。"""

    warnings = []

    try:
        original = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        print(f"[编码错误] {path.relative_to(ROOT)}")
        return False, 1

    text = original.replace("\r\n", "\n")
    lines = text.splitlines()

    output = []
    fence = None

    # 数学块状态
    math_block = None
    math_start = 0
    math_index = 0
    math_content = []

    for number, line in enumerate(lines, start=1):

        stripped = line.strip()

        # 检查明显的乱码替换字符
        if "\ufffd" in line:
            warnings.append(
                (number, "发现 Unicode 乱码替换字符")
            )

        # 处理多行数学公式
        if math_block is not None:

            expected = (
                r"\]" if math_block == r"\[" else "$$"
            )

            if stripped == expected:

                check_formula(
                    "\n".join(math_content),
                    math_start,
                    warnings
                )

                # 仅在找到完整结束符后转换
                output[math_index] = "```math"
                output.append("```")

                math_block = None
                math_content = []

            else:
                math_content.append(line)
                output.append(line)

            continue

        # 保护代码块
        match = FENCE.match(line)

        if fence is not None:

            output.append(line)

            if match:
                marker, info = match.groups()

                if (
                    marker[0] == fence[0]
                    and len(marker) >= len(fence)
                    and not info.strip()
                ):
                    fence = None

            continue

        if match:

            marker, info = match.groups()
            fence = marker

            # 删除代码块语言后面多余的 id 属性
            clean_info = re.sub(
                r'\s+id="[^"]+"',
                "",
                info
            )

            prefix = line[:match.start(1)]
            output.append(prefix + marker + clean_info)

            continue

        # 跳过缩进代码，避免错误修改代码内容
        if line.startswith("    ") or line.startswith("\t"):
            output.append(line)
            continue

        # 多行独立公式的开始位置
        if stripped in (r"\[", "$$"):

            math_block = stripped
            math_start = number
            math_index = len(output)
            math_content = []

            output.append(line)
            continue

        # 转换单行独立 LaTeX 公式
        single = re.fullmatch(
            r"\s*\\\[(.*?)\\\]\s*", line
        )

        if single:
            formula = single.group(1)

            check_formula(formula, number, warnings)

            output.extend(["```math", formula, "```"])
            continue

        # 已有单行双美元公式
        single = re.fullmatch(
            r"\s*\$\$(.*?)\$\$\s*", line
        )

        if single:
            formula = single.group(1)

            check_formula(formula, number, warnings)

            output.extend(["$$", formula, "$$"])
            continue

        # 普通行内数学公式
        output.append(
            process_inline(line, number, warnings)
        )

    if math_block is not None:
        warnings.append(
            (math_start, "多行数学公式未闭合")
        )

    if fence is not None:
        warnings.append(
            (len(lines), "Markdown 代码块未闭合")
        )

    updated = "\n".join(output)

    if text.endswith("\n"):
        updated += "\n"

    changed = updated != text
    relative = path.relative_to(ROOT)

    if changed:

        if fix:
            # 保留原有 CRLF 或 LF 换行风格
            if "\r\n" in original:
                updated = updated.replace("\n", "\r\n")

            path.write_bytes(updated.encode("utf-8"))
            print(f"[已修复] {relative}")
        else:
            print(f"[待修复] {relative}")

    for number, message in warnings:
        print(f"[警告] {relative}:{number} - {message}")

    if not changed and not warnings:
        print(f"[正常] {relative}")

    return changed, len(warnings)


def main():

    parser = argparse.ArgumentParser(
        description="GitHub Markdown 数学公式检查工具"
    )

    parser.add_argument(
        "--fix",
        action="store_true",
        help="自动修复能够确定的格式问题"
    )

    args = parser.parse_args()

    files = get_markdown_files()

    changed_count = 0
    warning_count = 0

    print("=" * 60)
    print("GitHub Markdown Checker")
    print("=" * 60)

    for path in files:

        changed, warnings = check_file(
            path, fix=args.fix
        )

        changed_count += int(changed)
        warning_count += warnings

    print("\n" + "=" * 60)
    print(f"扫描文件数量: {len(files)}")
    print(f"需要修复或已修复: {changed_count}")
    print(f"警告数量: {warning_count}")

    if not args.fix:
        print("当前为检查模式，未修改任何文件。")

    print("=" * 60)

    # 有待修复内容或警告时，返回非零退出码
    return int(
        warning_count > 0
        or (changed_count > 0 and not args.fix)
    )


if __name__ == "__main__":
    raise SystemExit(main())
