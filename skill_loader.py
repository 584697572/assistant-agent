from pathlib import Path  # 查找和读取技能目录中的文件。

import yaml  # 使用 PyYAML 读取 SKILL.md 顶部的技能名称和简介。


# 启动时扫描技能目录，先提供简介，按需返回完整的技能说明。
class SkillLoader:
    # 保存技能目录，创建空的技能字典，然后扫描目录。
    def __init__(self, skills_dir: Path):
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.scan()

    # 用两行 --- 分隔文件头和正文，文件头缺失时把全文作为正文。
    @staticmethod
    def parse_frontmatter(text: str) -> tuple[dict, str]:
        lines = text.splitlines(keepends=True)

        if not lines or lines[0].rstrip("\r\n") != "---":
            return {}, text

        closing_index = None
        for index, line in enumerate(lines[1:], start=1):
            if line.rstrip("\r\n") == "---":
                closing_index = index
                break

        if closing_index is None:
            return {}, text

        frontmatter = "".join(lines[1:closing_index])
        body = "".join(lines[closing_index + 1:]).strip()

        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError:
            metadata = {}

        if not isinstance(metadata, dict):
            metadata = {}

        return metadata, body

    # 扫描技能目录，把每个技能的名称、描述和完整文件内容存进字典。
    def scan(self) -> None:
        self.skills.clear()

        if not self.skills_dir.exists():
            return

        skills_root = self.skills_dir.resolve()

        for manifest in sorted(self.skills_dir.glob("*/SKILL.md")):
            if not manifest.is_file():
                continue

            # 文件可能是链接，读取前要检查实际目标仍在技能目录中。
            if not manifest.resolve().is_relative_to(skills_root):
                continue

            content = manifest.read_text(encoding="utf-8")
            metadata, body = self.parse_frontmatter(content)

            raw_name = metadata.get("name")
            if isinstance(raw_name, str):
                name = raw_name.strip()
            else:
                name = ""

            if not name:
                name = manifest.parent.name

            raw_description = metadata.get("description")
            if isinstance(raw_description, str):
                description = raw_description.strip()
            else:
                description = ""

            if not description:
                description = body.split("\n", 1)[0]

            # 没有简介时可能取到了 Markdown 标题，去掉标题符号并合并多余空白。
            description = " ".join(description.lstrip("# ").split())

            self.skills[name] = {
                "name": name,
                "description": description,
                "content": content,
            }

    # 把每个技能的名称和描述整理成一行，供系统提示词使用。
    def catalog(self) -> str:
        if not self.skills:
            return "（未找到可用技能）"

        lines = []
        for skill in self.skills.values():
            name = skill["name"]
            description = skill["description"]
            lines.append(f"- {name}：{description}")

        return "\n".join(lines)

    # 按技能名返回完整的 SKILL.md，找不到时列出可用名称。
    def load(self, name: str) -> str:
        skill = self.skills.get(name)
        if skill is not None:
            return skill["content"]

        available = ", ".join(self.skills.keys())
        if not available:
            available = "无"
        return f"未找到技能「{name}」。可用技能：{available}"
